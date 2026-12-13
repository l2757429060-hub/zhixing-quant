# Start Qwen self-training stack:
#   1) dashboard (password protected) on 127.0.0.1:8091
#   2) chatbot gateway on 127.0.0.1:8090  (web UI + wechat bridge commands)
#   3) Cloudflare tunnel qwen-dashboard -> 8091
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File qwen_tuning\start_dashboard.ps1
#
# Concurrent-launch fix (q-542, 2026-12-07):
#   Old version did a bare "Test-PortListening -> Start-Process", so two shells started
#   at the same time both saw the port free and spawned two web_dashboard processes
#   fighting over the same logs/app.log rotation (WinError 32).
#   Now the whole check-and-start section is wrapped in a named mutex
#   (Local\AStock-QwenDashboard-Launch) and the spawned pid is persisted to
#   launcher_state.json. The late launcher must wait for the lock; once it gets it,
#   either the port is already listening or the recorded pid is still alive, so it
#   skips. Instance count stays at 1. Waiting for the port bind also happens inside
#   the lock (otherwise "release then probe" still hits the pre-bind window).
#
# Pid-reuse guard (q-574, 2026-12-07):
#   Test-PidAlive used to be a bare "does this pid exist?" check. Windows reuses
#   pids aggressively (after a reboot the ledger pid can belong to notepad.exe while
#   8091 is idle), so the launcher concluded "dashboard already running" and skipped
#   the start forever: a free port and a recorded pid that is some unrelated process.
#   Identity is now verified three ways before skipping:
#     1) the live process' CreationDate must match the start time recorded when we
#        spawned it (pid reuse always means a later creation time);
#     2) its command line must contain the service markers (qwen_tuning.web_dashboard
#        for 8091, gateway.py + 8090 for 8090);
#     3) if neither fact is readable (permission/race), stay conservative and skip.
#   A mismatch logs "ignore_pid_reused", clears the stale ledger entry and starts.
#   Old state files that only carry an int pid keep working: the marker check degrades
#   to a pure existence check when the fake/real process table has no row for that pid.
#
# Old-format self-heal (q-590, 2026-12-07):
#   q-574 之前的状态文件只记 pids（一个 int），没有 proc_idents 里的启动时间。
#   这种旧台账落到判活逻辑里，时间比对这一步永远是空的，只剩命令行标记兜底：
#   一旦读不到命令行（权限、进程刚起、WMI 慢），判定就退化成 "unverifiable"（保守跳过），
#   万一这个 pid 其实已经被别的进程复用，就会一直跳过、8091/8090 永远起不来。
#   所以每次启动在拿到 mutex 之后先做一遍自愈：凡是「有 pid、没有 start_ticks」的服务，
#   把当前存活进程的 CreationDate 记进 proc_idents（一次性采纳基线，不改 pids、不清条目）。
#   自愈之后同一份旧文件再进来就有时间戳可比，判活不再只靠命令行；读不到进程信息
#   （已退出 / 无权限 / dry-run 假表缺行）就原样跳过，绝不臆造。旧格式因此逐次升级。
#
# Event-log growth cap (q-560, 2026-12-07):
#   launcher_events.jsonl is append-only and one JSON line per event (4-13 lines a run),
#   so it grows forever and a single file with years of launcher history becomes a
#   pain to read/parse. Before each append the file size is checked; once it reaches
#   $EventFileMaxBytes (1MB by default) the whole file is renamed to
#   launcher_events.jsonl.1 (overwriting an older .1, no .2/.3 chain) and this run's
#   events start a fresh file. Rotation happens at most once per launcher run, so all
#   events of one run stay together in the new file.
#   Rotation is best-effort: if another process holds the old file open and the
#   rename fails, the event is still appended (never block startup for log hygiene).
#
# For tests: -DryRun -StateDir <tmp> -SkipTunnel uses a fake port table / fake process
#   table so tests/test_start_dashboard_mutex.py can fire two launches concurrently
#   and assert the "start" record appears exactly once. -EventFileMaxBytes lower the
#   rotation threshold so tests/test_start_dashboard_events_rotation.py does not need
#   a real 1MB fixture.

param(
    [switch]$DryRun,
    [string]$StateDir = "",
    [switch]$SkipTunnel,
    [int]$MutexTimeoutSec = 45,
    [int]$BindWaitSec = 12,
    [int]$SimulateBindMs = 500,
    [long]$EventFileMaxBytes = 1048576
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$LogDir = Join-Path $ProjectRoot "data\logs"
$Cloudflared = "D:\Tools\cloudflared\cloudflared.exe"
$TunnelConfig = "C:\Users\user\.cloudflared\qwen-dashboard.yml"

# Session-scoped named mutex: Global\ needs SeCreateGlobalPrivilege which a normal
# account does not have; the dashboard is a single-desktop-session service, so
# Local\ is enough to dedupe.
$MutexName = "Local\AStock-QwenDashboard-Launch"

if ($DryRun -and -not $StateDir) {
    Write-Host "[start_dashboard] ERROR: -DryRun requires -StateDir"
    exit 2
}

$StateRoot = if ($DryRun) { $StateDir } else { $LogDir }
New-Item -ItemType Directory -Force -Path $StateRoot | Out-Null
$StateFile = Join-Path $StateRoot "launcher_state.json"
$EventFile = Join-Path $StateRoot "launcher_events.jsonl"
$EventArchive = "$EventFile.1"
if ($EventFileMaxBytes -le 0) { $EventFileMaxBytes = 1048576 }

# 本轮是否已经轮转过：只轮转一次，避免一次启动里把刚写的行又挪走（q-560）。
$script:EventsRotatedThisRun = $false

function Invoke-LauncherEventsRotation {
    # 追加前的大小检查：>= 阈值就把整份旧日志改名成 .1（覆盖更旧的 .1，不做 .2/.3 链）。
    # 返回归档文件路径（发生了轮转）或 $null（未超阈值 / 本轮已轮转过 / 轮转失败）。
    if ($script:EventsRotatedThisRun) { return $null }
    if (-not (Test-Path -LiteralPath $EventFile)) { return $null }
    try {
        $len = (Get-Item -LiteralPath $EventFile).Length
    } catch {
        return $null
    }
    if ($len -lt $EventFileMaxBytes) { return $null }
    try {
        if (Test-Path -LiteralPath $EventArchive) {
            Remove-Item -LiteralPath $EventArchive -Force
        }
        Move-Item -LiteralPath $EventFile -Destination $EventArchive -Force
        $script:EventsRotatedThisRun = $true
        return $EventArchive
    } catch {
        # 另一个 launcher 正在追加（持有 FileShare.Read 句柄）→ 改名失败；
        # 日志卫生绝不能挡住启动，照常追加，下一轮再轮转。
        return $null
    }
}

function Write-LauncherEvent {
    param([string]$Kind, [string]$Detail = "")
    $rotated = Invoke-LauncherEventsRotation
    $rec = [pscustomobject]@{
        ts      = (Get-Date).ToString("o")
        pid     = $PID
        kind    = $Kind
        detail  = $Detail
        dry_run = [bool]$DryRun
        rotated = $rotated
    }
    $line = ($rec | ConvertTo-Json -Compress) + [Environment]::NewLine
    $enc = New-Object System.Text.UTF8Encoding($false)
    for ($i = 0; $i -lt 20; $i++) {
        try {
            [System.IO.File]::AppendAllText($EventFile, $line, $enc)
            return
        } catch {
            Start-Sleep -Milliseconds 25
        }
    }
}

function ConvertTo-HashtableDeep {
    param($Node)
    if ($null -eq $Node) { return $null }
    if ($Node -is [System.Collections.IDictionary]) {
        $h = @{}
        foreach ($k in @($Node.Keys)) { $h[$k] = ConvertTo-HashtableDeep $Node[$k] }
        return $h
    }
    if ($Node -is [System.Management.Automation.PSCustomObject]) {
        $h = @{}
        foreach ($p in $Node.PSObject.Properties) { $h[$p.Name] = ConvertTo-HashtableDeep $p.Value }
        return $h
    }
    return $Node
}

function Get-LauncherState {
    $blank = @{ version = 1; ports = @{}; pids = @{}; proc_idents = @{}; procs = @{} }
    if (-not (Test-Path -LiteralPath $StateFile)) { return $blank }
    try {
        $raw = Get-Content -LiteralPath $StateFile -Raw -Encoding UTF8
        if ([string]::IsNullOrWhiteSpace($raw)) { return $blank }
        $h = ConvertTo-HashtableDeep ($raw | ConvertFrom-Json)
        if (-not $h.ContainsKey("ports")) { $h["ports"] = @{} }
        if (-not $h.ContainsKey("pids")) { $h["pids"] = @{} }
        # q-574: 身份台账（pid + 启动时间）与 dry-run 假进程表，缺了就补空表，
        # 保证后续 .ContainsKey / .Remove 不用到处判空。
        if (-not $h.ContainsKey("proc_idents")) { $h["proc_idents"] = @{} }
        if (-not $h.ContainsKey("procs")) { $h["procs"] = @{} }
        foreach ($k in @("ports", "pids", "proc_idents", "procs")) {
            $h[$k] = ConvertTo-HashtableDeep $h[$k]
            if (-not ($h[$k] -is [hashtable])) { $h[$k] = @{} }
        }
        return $h
    } catch {
        return $blank
    }
}

function Save-LauncherState {
    param([hashtable]$St)
    $tmp = "$StateFile.tmp"
    $json = $St | ConvertTo-Json -Depth 8
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($tmp, $json, $enc)
    Move-Item -LiteralPath $tmp -Destination $StateFile -Force
}

function Test-PortListening {
    param([int]$Port)
    if ($DryRun) {
        $st = Get-LauncherState
        if ($st.ports.ContainsKey("$Port")) { return [bool]$st.ports["$Port"].listening }
        return $false
    }
    return [bool](Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

function Get-ProcStartTicks {
    param([int]$ProcId)
    try {
        return [System.Diagnostics.Process]::GetProcessById($ProcId).StartTime.ToUniversalTime().Ticks
    } catch {
        return $null
    }
}

function Get-ProcessFacts {
    # q-574: 把一个 pid 变成「这个进程到底是谁」的一组事实。
    # 返回 @{ exists; start_ticks; cmdline; name; source }。
    # -DryRun 时从 state.procs 假进程表取：表里没这条 → 沿用旧语义（只要有 pid 就当活），
    # 这样 q-542 的老测试（pids 只写 int）不会因为本次改动变红。
    param([int]$ProcId, [hashtable]$St)
    if ($DryRun) {
        $tbl = $St["procs"]
        $key = "$ProcId"
        if (-not ($tbl -is [hashtable]) -or -not $tbl.ContainsKey($key)) {
            return @{ exists = $true; start_ticks = $null; cmdline = $null; name = $null; source = "dryrun_missing" }
        }
        $row = ConvertTo-HashtableDeep $tbl[$key]
        if ($row -is [hashtable]) {
            return @{
                exists      = $true
                start_ticks = $row["start_ticks"]
                cmdline     = $row["cmdline"]
                name        = $row["name"]
                source      = "dryrun_table"
            }
        }
        return @{ exists = $true; start_ticks = $null; cmdline = $null; name = $null; source = "dryrun_table" }
    }
    $procObj = Get-Process -Id $ProcId -ErrorAction SilentlyContinue
    if (-not $procObj) { return @{ exists = $false; source = "os" } }
    $ticks = $null
    try { $ticks = $procObj.StartTime.ToUniversalTime().Ticks } catch { }
    $cmdline = $null
    $name = $procObj.ProcessName
    try {
        $ci = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcId" -ErrorAction SilentlyContinue
        if ($ci) {
            if ($ci.CommandLine) { $cmdline = [string]$ci.CommandLine }
            if ($ci.Name) { $name = [string]$ci.Name }
        }
    } catch {
        # 读不到命令行（权限/进程已退出竞态）就留空，由调用方按保守口径处理
    }
    return @{ exists = $true; start_ticks = $ticks; cmdline = $cmdline; name = $name; source = "os" }
}

function Test-PidAlive {
    # q-574: 台账 pid 存在 ≠ 我们的服务还活着。返回 @{ alive; reason; pid }。
    # reason 取值：no_pid/blank_pid/bad_pid/dead = 明确没活；
    #              reused_start/reused_marker = pid 被别的进程复用（调用方要清台账再起）；
    #              verified/marker_only/unverifiable = 当作活着，跳过启动。
    param([hashtable]$St, [string]$Key, [string[]]$Markers = @())
    if (-not $St["pids"].ContainsKey($Key)) { return @{ alive = $false; reason = "no_pid"; pid = $null } }
    $procIdRaw = $St["pids"][$Key]
    if (-not $procIdRaw) { return @{ alive = $false; reason = "blank_pid"; pid = $null } }
    $procIdInt = 0
    if (-not [int]::TryParse([string]$procIdRaw, [ref]$procIdInt)) {
        return @{ alive = $false; reason = "bad_pid"; pid = $null }
    }

    $facts = Get-ProcessFacts -ProcId $procIdInt -St $St
    if (-not $facts.exists) { return @{ alive = $false; reason = "dead"; pid = $procIdInt } }

    $ident = $null
    if ($St["proc_idents"].ContainsKey($Key)) {
        $ident = ConvertTo-HashtableDeep $St["proc_idents"][$Key]
    }

    # 1) 启动时间对不上 = 这个 pid 是后来才被复用的新进程（Windows 不复用已结束 pid 的创建时间）
    $identTicks = $null
    if ($ident -is [hashtable]) { $identTicks = $ident["start_ticks"] }
    if ($identTicks -and $facts.start_ticks) {
        # 1 秒 = 10,000,000 ticks；留 2 秒容差，只挡「明显是另一个进程」
        if ([Math]::Abs([long]$facts.start_ticks - [long]$identTicks) -gt 20000000) {
            return @{ alive = $false; reason = "reused_start"; pid = $procIdInt; seen = $facts.name }
        }
    }

    # 2) 命令行标记：能读到就必须全部命中；读不到不据此判死
    if ($Markers.Count -gt 0) {
        if ($facts.cmdline) {
            foreach ($m in $Markers) {
                if (-not $facts.cmdline.Contains($m)) {
                    return @{ alive = $false; reason = "reused_marker"; pid = $procIdInt; seen = $facts.name }
                }
            }
        } elseif (-not $identTicks) {
            return @{ alive = $true; reason = "unverifiable"; pid = $procIdInt }
        }
    }

    if ($identTicks) { return @{ alive = $true; reason = "verified"; pid = $procIdInt } }
    if ($facts.cmdline) { return @{ alive = $true; reason = "marker_only"; pid = $procIdInt } }
    return @{ alive = $true; reason = "unverifiable"; pid = $procIdInt }
}

function Set-PidIdentity {
    # q-574: 起进程后把 pid + 启动时间写进台账；dry-run 同时补一行假进程表，
    # 让下一次启动（以及测试）能走完整的身份核验路径。
    param([hashtable]$St, [string]$Key, [int]$ProcId, [string[]]$Markers = @())
    $ticks = Get-ProcStartTicks -ProcId $ProcId
    if ($DryRun) {
        $ticks = 638000000000000000 + $ProcId
        $St["procs"]["$ProcId"] = @{
            name        = "python.exe"
            cmdline     = (@($Markers) -join " ") + " (dry-run)"
            start_ticks = $ticks
        }
    }
    $St["pids"][$Key] = $ProcId
    $St["proc_idents"][$Key] = @{
        pid         = $ProcId
        start_ticks = $ticks
        markers     = (@($Markers) -join ",")
    }
}

function Clear-PidEntry {
    param([hashtable]$St, [string]$Key)
    if ($St["pids"].ContainsKey($Key)) { $St["pids"].Remove($Key) | Out-Null }
    if ($St["proc_idents"].ContainsKey($Key)) { $St["proc_idents"].Remove($Key) | Out-Null }
}

function Repair-PidIdentities {
    # q-590: 旧格式自愈。返回修好的 "key pid=NNN start_ticks=NNN" 列表（空列表=无事可做）。
    # 只补、不改：pids 保持原样，proc_idents 只填 start_ticks 缺失的条目。
    # 已有 start_ticks 的条目一律不动（那是 spawn 时钉下的真正基线，比事后补的准）。
    $st = Get-LauncherState
    $healed = @()
    $changed = $false
    foreach ($key in @($st["pids"].Keys)) {
        $procIdInt = 0
        if (-not [int]::TryParse([string]$st["pids"][$key], [ref]$procIdInt)) { continue }
        $ident = $null
        if ($st["proc_idents"].ContainsKey($key)) {
            $ident = ConvertTo-HashtableDeep $st["proc_idents"][$key]
        }
        $existingTicks = $null
        if ($ident -is [hashtable]) { $existingTicks = $ident["start_ticks"] }
        if ($existingTicks -and [long]$existingTicks -gt 0) { continue }

        $facts = Get-ProcessFacts -ProcId $procIdInt -St $st
        if (-not $facts.exists -or -not $facts.start_ticks) { continue }
        if ([long]$facts.start_ticks -le 0) { continue }

        $markers = ""
        if ($ident -is [hashtable] -and $ident["markers"]) { $markers = [string]$ident["markers"] }
        $st["proc_idents"][$key] = @{
            pid         = $procIdInt
            start_ticks = [long]$facts.start_ticks
            markers     = $markers
            source      = "healed_old_state"
        }
        $healed += "$key pid=$procIdInt start_ticks=$($facts.start_ticks)"
        $changed = $true
    }
    if ($changed) { Save-LauncherState $st }
    if ($healed.Count -gt 0) { return $healed }
    return @()
}

function Test-QwenTunnelRunning {
    if ($DryRun) {
        $st = Get-LauncherState
        if ($st.pids.ContainsKey("cloudflared")) { return [bool]$st.pids["cloudflared"] }
        return $false
    }
    $procs = Get-CimInstance Win32_Process -Filter "Name='cloudflared.exe'" -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        if ($p.CommandLine -and $p.CommandLine.Contains("qwen-dashboard.yml")) { return $true }
    }
    return $false
}

function Wait-PortBound {
    param([int]$Port, [int]$TimeoutSec)
    if ($DryRun) { return $true }
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        if (Test-PortListening -Port $Port) { return $true }
        Start-Sleep -Milliseconds 250
    }
    return [bool](Test-PortListening -Port $Port)
}

$mutex = New-Object System.Threading.Mutex($false, $MutexName)
$acquired = $false
try {
    try {
        $acquired = $mutex.WaitOne([TimeSpan]::FromSeconds($MutexTimeoutSec))
    } catch [System.Threading.AbandonedMutexException] {
        # Previous launcher crashed without releasing; take over instead of hanging.
        $acquired = $true
    }

    if (-not $acquired) {
        Write-LauncherEvent -Kind "skip_mutex_busy" -Detail "waited ${MutexTimeoutSec}s"
        Write-Host "[start_dashboard] SKIP: another launcher holds $MutexName for > ${MutexTimeoutSec}s"
    } else {
        try {
            Write-LauncherEvent -Kind "enter"

            # q-590: 旧台账没有启动时间 → 用当前进程的 CreationDate 补齐（一次性基线），
            # 之后判活有时间可查，不必只靠命令行标记兜底。
            $healedIdentities = Repair-PidIdentities
            foreach ($h in @($healedIdentities)) {
                if ($h) { Write-LauncherEvent -Kind "heal_pid_ident" -Detail ([string]$h) }
            }


            # Dashboard: 8091 (auth enabled, trusts X-Forwarded-* headers from the tunnel)
            $st = Get-LauncherState
            if (Test-PortListening -Port 8091) {
                Write-LauncherEvent -Kind "skip_listening" -Detail "8091 dashboard"
            } else {
                $alive = Test-PidAlive -St $st -Key "dashboard" -Markers @("qwen_tuning.web_dashboard", "8091")
                if ($alive.alive) {
                    Write-LauncherEvent -Kind "skip_pid_alive" -Detail "dashboard pid=$($st.pids['dashboard']) ($($alive.reason))"
                } else {
                    if ($alive.reason -eq "reused_start" -or $alive.reason -eq "reused_marker") {
                        Clear-PidEntry -St $st -Key "dashboard"
                        Save-LauncherState $st
                        Write-LauncherEvent -Kind "ignore_pid_reused" -Detail "dashboard pid=$($alive.pid) $($alive.reason) seen=$($alive.seen) -> start"
                    }
                    if ($DryRun) {
                        $fakePid = 4101
                        Set-PidIdentity -St $st -Key "dashboard" -ProcId $fakePid -Markers @("qwen_tuning.web_dashboard", "8091")
                        Save-LauncherState $st
                        Start-Sleep -Milliseconds $SimulateBindMs
                        $st = Get-LauncherState
                        $st.ports["8091"] = @{ listening = $true; pid = $fakePid }
                        Save-LauncherState $st
                        Write-LauncherEvent -Kind "start" -Detail "dashboard 8091 pid=$fakePid (dry-run)"
                    } else {
                        $proc = Start-Process -FilePath $Python `
                            -ArgumentList "-m", "qwen_tuning.web_dashboard", "--host", "127.0.0.1", "--port", "8091", "--trust-proxy" `
                            -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
                            -RedirectStandardOutput (Join-Path $LogDir "web_dashboard.out.log") `
                            -RedirectStandardError (Join-Path $LogDir "web_dashboard.err.log")
                        $st = Get-LauncherState
                        Set-PidIdentity -St $st -Key "dashboard" -ProcId $proc.Id -Markers @("qwen_tuning.web_dashboard", "8091")
                        Save-LauncherState $st
                        Write-LauncherEvent -Kind "start" -Detail "dashboard 8091 pid=$($proc.Id)"
                        if (Wait-PortBound -Port 8091 -TimeoutSec $BindWaitSec) {
                            $st = Get-LauncherState
                            $st.ports["8091"] = @{ listening = $true; pid = $proc.Id }
                            Save-LauncherState $st
                        } else {
                            Write-LauncherEvent -Kind "warn_bind_timeout" -Detail "dashboard 8091"
                        }
                    }
                }
            }

            # Chatbot gateway: 8090 (web chat + /internal/command for the wechat bridge)
            $st = Get-LauncherState
            if (Test-PortListening -Port 8090) {
                Write-LauncherEvent -Kind "skip_listening" -Detail "8090 gateway"
            } else {
                $alive = Test-PidAlive -St $st -Key "gateway" -Markers @("gateway.py", "8090")
                if ($alive.alive) {
                    Write-LauncherEvent -Kind "skip_pid_alive" -Detail "gateway pid=$($st.pids['gateway']) ($($alive.reason))"
                } else {
                    if ($alive.reason -eq "reused_start" -or $alive.reason -eq "reused_marker") {
                        Clear-PidEntry -St $st -Key "gateway"
                        Save-LauncherState $st
                        Write-LauncherEvent -Kind "ignore_pid_reused" -Detail "gateway pid=$($alive.pid) $($alive.reason) seen=$($alive.seen) -> start"
                    }
                    if ($DryRun) {
                        $fakePid = 4102
                        Set-PidIdentity -St $st -Key "gateway" -ProcId $fakePid -Markers @("gateway.py", "8090")
                        Save-LauncherState $st
                        Start-Sleep -Milliseconds $SimulateBindMs
                        $st = Get-LauncherState
                        $st.ports["8090"] = @{ listening = $true; pid = $fakePid }
                        Save-LauncherState $st
                        Write-LauncherEvent -Kind "start" -Detail "gateway 8090 pid=$fakePid (dry-run)"
                    } else {
                        $proc = Start-Process -FilePath $Python `
                            -ArgumentList "webui\gateway.py", "--port", "8090" `
                            -WorkingDirectory $ProjectRoot -WindowStyle Hidden -PassThru `
                            -RedirectStandardOutput (Join-Path $LogDir "gateway.out.log") `
                            -RedirectStandardError (Join-Path $LogDir "gateway.err.log")
                        $st = Get-LauncherState
                        Set-PidIdentity -St $st -Key "gateway" -ProcId $proc.Id -Markers @("gateway.py", "8090")
                        Save-LauncherState $st
                        Write-LauncherEvent -Kind "start" -Detail "gateway 8090 pid=$($proc.Id)"
                        if (Wait-PortBound -Port 8090 -TimeoutSec $BindWaitSec) {
                            $st = Get-LauncherState
                            $st.ports["8090"] = @{ listening = $true; pid = $proc.Id }
                            Save-LauncherState $st
                        } else {
                            Write-LauncherEvent -Kind "warn_bind_timeout" -Detail "gateway 8090"
                        }
                    }
                }
            }

            # Cloudflare tunnel (qwen-dashboard -> 8091)
            $st = Get-LauncherState
            if ($SkipTunnel) {
                Write-LauncherEvent -Kind "skip_flag" -Detail "cloudflared (SkipTunnel)"
            } elseif (-not (Test-Path $Cloudflared) -or -not (Test-Path $TunnelConfig)) {
                Write-LauncherEvent -Kind "skip_missing" -Detail "cloudflared binary or tunnel config missing"
            } elseif (Test-QwenTunnelRunning) {
                Write-LauncherEvent -Kind "skip_running" -Detail "cloudflared qwen-dashboard"
            } elseif ($DryRun) {
                $st.pids["cloudflared"] = $true
                Save-LauncherState $st
                Write-LauncherEvent -Kind "start" -Detail "cloudflared qwen-dashboard (dry-run)"
            } else {
                $proc = Start-Process -FilePath $Cloudflared `
                    -ArgumentList "tunnel", "--config", $TunnelConfig, "run", "qwen-dashboard" `
                    -WindowStyle Hidden -PassThru `
                    -RedirectStandardOutput (Join-Path $LogDir "cloudflared_qwen.out.log") `
                    -RedirectStandardError (Join-Path $LogDir "cloudflared_qwen.err.log")
                Write-LauncherEvent -Kind "start" -Detail "cloudflared pid=$($proc.Id)"
            }
        } finally {
            Write-LauncherEvent -Kind "exit"
            try { $mutex.ReleaseMutex() } catch { }
        }
    }
} finally {
    $mutex.Dispose()
}

exit 0

