<#
  离线蒸馏窗口：起 35B 老师 -> 等 /v1/models -> 跑有界会话 -> 停老师。

  为什么是「有界」：2000 条样本按单条数十秒算是十几小时，一晚跑不完，
  必须按晚分段累积（samples.jsonl 天然续跑，manifest 记 stop_reason=budget）。
  为什么拒绝 02:00-04:10：那是夜间训练窗口，同一块 8GB 显存不许并存两个 GPU 作业。
  为什么还要查进程：时间闸门只防「按计划起跑」，防不了昨夜训练超时拖到 04:10 之后；
  训练进程还在就直接拒绝，宁缺一晚也不抢显存（曾见 OSError 6 句柄冲突）。

  用法：
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\distill_window.ps1 -BudgetSeconds 3600
    powershell ... -File scripts\distill_window.ps1 -Until 07:50
    powershell ... -File scripts\distill_window.ps1 -BudgetSeconds 3600 -Task 'announcement_extract,kb_qa,ai_review'
    （-Task 的值必须带引号：PowerShell 会把裸写的逗号拆成数组，[string]$Task 接不住，
      2026-12-07 23:26 手工起窗口就这样失败过一次，白等一轮）
  为什么有 -Task：q-355 体检显示 factor_expr 已 767 条（51.8%），需求占比只有约 8%，
  缺口全在 announcement_extract/kb_qa/ai_review。窗口默认四任务混采只会继续放大偏斜，
  所以这里把蒸馏批次的 --task 透传出来，补采时只跑缺的三类。
  退出码：0 达 target / 1 本次未达（正常，可续跑）/ 2 老师不在线 / 3 时间窗或训练进程占用 / 4 老师起不来 / 5 内存见底主动轮换（窗口内自动续跑）
#>
[CmdletBinding()]
param(
    [int]$BudgetSeconds = 3600,
    [string]$Until = '',
    [int]$Target = 2000,
    [string]$Task = '',
    [switch]$DryRun,
    [switch]$KeepTeacher
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$logDir = Join-Path $root 'data\logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir 'distill_window.log'
$runLedger = Join-Path $logDir 'distill_window_runs.jsonl'
$manifest = Join-Path $root 'data\reports\qwen_tuning\distill_batch\manifest.json'

function Write-Log([string]$text) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
    Write-Output $line
}

function Get-DistillDone {
    # done 以 hashes.jsonl 的唯一 hash 为准，manifest 只作兜底。
    # 原因：manifest 只在整窗收尾时写一次，窗口在跑的几小时里它一直是上一次的旧数
    # （2026-12-07 06:35 那个窗口跑了 40 分钟、样本已到 1157，manifest 还写着 1026），
    # 于是台账的 done_before/done_after/added 会集体算错，上游也会误判成「停滞」。
    $hashes = Join-Path $root 'data\reports\qwen_tuning\distill_batch\hashes.jsonl'
    if (Test-Path -LiteralPath $hashes) {
        try {
            $seen = @{}
            foreach ($line in [System.IO.File]::ReadLines($hashes)) {
                $line = $line.Trim()
                if (-not $line) { continue }
                try {
                    $h = ($line | ConvertFrom-Json).hash
                } catch { continue }
                if ($h) { $seen[$h] = 1 }
            }
            if ($seen.Count -gt 0) { return [int]$seen.Count }
        } catch {
            # 读坏了就退回 manifest 口径，不因为读数失败把整窗判成 0
        }
    }
    if (-not (Test-Path -LiteralPath $manifest)) { return 0 }
    try {
        return [int](Get-Content -LiteralPath $manifest -Raw -Encoding UTF8 | ConvertFrom-Json).done
    } catch {
        return -1
    }
}

function Test-IsOwnDescendant {
    # 2026-12-07 修（6044 案）：while 第二圈会把本脚本刚起的 distill_batch 当成
    # 「另一个蒸馏会话」直接 BLOCK 退出，留下孤儿 worker + 孤儿老师无人续跑。
    # 判据改为「沿父链往上能找到本 PowerShell pid 的就是自己的」，自己的不算多开。
    param([int]$ChildPid, [int]$SelfPid, [int]$Depth = 6)
    $cur = $ChildPid
    for ($i = 0; $i -lt $Depth; $i++) {
        $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$cur" -ErrorAction SilentlyContinue
        if (-not $proc) { return $false }
        $ppid = [int]$proc.ParentProcessId
        if ($ppid -eq $SelfPid) { return $true }
        if ($ppid -le 0 -or $ppid -eq $cur) { return $false }
        $cur = $ppid
    }
    return $false
}

function Test-GpuOwnerRunning {
    # 两类进程不许多开：夜间训练（self_train_loop）与另一个蒸馏会话（distill_batch）。
    # 同一份 safetensors 并发加载会抢句柄报 OSError 6，宁可这一晚空转也不并发。
    param([int]$SelfPid = $PID)
    try {
        $procs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction Stop)
    } catch {
        Write-Host "WARN: 无法枚举进程，跳过互斥检查"
        return ''
    }
    foreach ($p in $procs) {
        if ($p.CommandLine -and $p.CommandLine -match 'self_train_loop') {
            return "训练进程 pid=$($p.ProcessId)"
        }
    }
    foreach ($p in $procs) {
        if ($p.CommandLine -and $p.CommandLine -match 'distill_batch') {
            if (Test-IsOwnDescendant -ChildPid ([int]$p.ProcessId) -SelfPid $SelfPid) { continue }
            return "另一个蒸馏会话 pid=$($p.ProcessId)"
        }
    }
    return ''
}

function Test-Teacher {
    try {
        $resp = Invoke-WebRequest -Uri 'http://127.0.0.1:8081/v1/models' -TimeoutSec 3 -UseBasicParsing
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Get-FreeRamGb {
    try {
        $os = Get-CimInstance -ClassName Win32_OperatingSystem -ErrorAction Stop
        return [math]::Round($os.FreePhysicalMemory / 1MB, 2)
    } catch {
        return $null
    }
}

function Wait-FreeRam([double]$MinGb = 3.0, [int]$TimeoutSec = 90) {
    # 老师刚死时物理内存还没释放完：08:35 那次重启就是在「旧进程刚倒、内存还挂着」时
    # 起新老师，卡在 load_model 直接没了，白等 180 秒。所以起之前先等内存回来。
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $free = Get-FreeRamGb
        if ($null -eq $free -or $free -ge $MinGb) { return $free }
        Start-Sleep -Seconds 5
    }
    return (Get-FreeRamGb)
}

$clock = (Get-Date).TimeOfDay
# -DryRun：只把要交给 distill_batch 的参数打印出来就退出，不查 GPU、不起老师。
# 用途：-Task 透传这类「只在真跑时才生效」的改动，没法在不占显存的前提下验证；
# 有了这条，单测直接断言 argv，不用等一个真窗口。
if ($DryRun) {
    $dryArgs = @('-u', '-m', 'qwen_tuning.distill_batch', '--backend', 'http',
                 '--target', "$Target", '--budget-seconds', "$BudgetSeconds")
    if ($Until) { $dryArgs += @('--until', $Until) }
    if ($Task) { $dryArgs += @('--task', $Task) }
    Write-Output ('DRYRUN ' + ($dryArgs -join ' '))
    exit 0
}
if ($clock -ge [TimeSpan]'02:00' -and $clock -lt [TimeSpan]'04:10') {
    Write-Log 'BLOCK: 02:00-04:10 是夜间训练窗口，拒绝起第二个 GPU 作业'
    exit 3
}
$gpuOwner = Test-GpuOwnerRunning
if ($gpuOwner) {
    Write-Log "BLOCK: $gpuOwner 仍在跑，拒绝起第二个 GPU 作业"
    exit 3
}

$doneBefore = Get-DistillDone
# 老师（35B Q3_K_XL + 专家层在 CPU）不是稳定长跑选手：2026-12-07 实测 07:19 跑 44 分钟、
# 08:07 跑 9 分钟、08:34 跑 19 分钟，三次都是日志停在生成半句、无 CUDA/OOM 行、无 WER 事件；
# 死前 4 分钟工作集 15.7→17.5GB、系统可用内存 3.4→1.3GB、生成速度 7.6→3.3 t/s（开始换页）。
# 所以不是「等它死再止损」，而是「内存见底就主动轮换」：distill 到阈值回 exit=5，
# 本脚本停老师、等内存回收、起新的、把剩余预算接着跑。轮换有成本（每次约 45s 加载），
# 但比在 3 t/s 的换页里慢慢熬到猝死划算。
$windowDeadline = (Get-Date).AddSeconds([math]::Max($BudgetSeconds, 60))
# 轮换次数按预算给：实测一轮 ≈ 5 分钟（14~24 条）+ 20 秒重载，一个小时窗口需要 12 轮左右。
# 固定写 8 会在预算还剩十几分钟时提前收工，等于白扔一截 GPU 时间。
$maxRestarts = [math]::Max(8, [int]([math]::Floor($BudgetSeconds / 240)))
$restarts = 0
$code = 1
$teacherProc = $null

while ($true) {
    $remaining = [int][math]::Floor((($windowDeadline - (Get-Date)).TotalSeconds))
    if ($remaining -lt 240) {
        Write-Log "STOP: 剩余预算 ${remaining}s < 240s，不再起新会话"
        break
    }

    if (-not (Test-Teacher)) {
        $free = Wait-FreeRam -MinGb 3.0 -TimeoutSec 90
        if ($null -ne $free) { Write-Log "起老师前可用内存 ${free}GB（阈值 3GB）" }
        $server = 'D:\Tools\llama-b12977\llama-server.exe'
        $model = 'D:\Models\Qwen4-35B-A3B-GGUF\UD-Q3_K_XL\Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf'
        $teacherLog = Join-Path $logDir ('teacher_8081_{0}' -f (Get-Date -Format 'yyyyMMdd_HHmm'))
        $ready = $false
        for ($try = 1; $try -le 2; $try++) {
            Write-Log "老师不在线，启动 llama-server（第 $try 次，日志 $teacherLog.err）"
            $teacherProc = Start-Process -FilePath $server -ArgumentList @(
                '-m', $model, '-c', '8192', '-np', '1', '--fit', 'on', '--fit-target', '512',
                '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-t', '12',
                '--host', '127.0.0.1', '--port', '8081', '--reasoning-budget', '0', '--no-webui'
            ) -RedirectStandardOutput "$teacherLog.out" -RedirectStandardError "$teacherLog.err" -WindowStyle Hidden -PassThru
            Write-Log "老师 pid=$($teacherProc.Id)，等待就绪（最多 180s）"
            for ($i = 0; $i -lt 60; $i++) {
                Start-Sleep -Seconds 3
                if (Test-Teacher) { $ready = $true; break }
            }
            if ($ready) { break }
            Write-Log 'FAIL: 老师 180 秒内未就绪'
            if ($teacherProc -and -not $teacherProc.HasExited) { Stop-Process -Id $teacherProc.Id -Force }
            $teacherProc = $null
            [void](Wait-FreeRam -MinGb 3.0 -TimeoutSec 60)
        }
        if (-not $ready) {
            $code = 4
            break
        }
        Write-Log '老师就绪'
    } else {
        Write-Log '老师已在线（不是本脚本起的，收尾不会停它）'
    }

    $doneRoundBefore = Get-DistillDone
    $pyArgs = @('-u', '-m', 'qwen_tuning.distill_batch', '--backend', 'http',
                '--target', "$Target", '--budget-seconds', "$remaining")
    if ($Until) { $pyArgs += @('--until', $Until) }
    if ($Task) {
        $pyArgs += @('--task', $Task)
        Write-Log "本次只采这些任务：$Task（其余任务不参与，避免继续放大配比偏斜）"
    }

    $env:PYTHONPATH = $root
    Push-Location $root
    # 已知坑：PS 5.1 下 $ErrorActionPreference='Stop' + 原生程序写 stderr 会抛 RemoteException
    # 把整段窗口打断；蒸馏的进度/告警走 stderr 是常态，这里临时降到 Continue 并保留退出码。
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $python @pyArgs 2>&1 | Tee-Object -FilePath (Join-Path $logDir 'distill_session_last.log')
        $code = $LASTEXITCODE
        if ($null -eq $code) { $code = 1 }
    } finally {
        $ErrorActionPreference = $prevEap
        Pop-Location
    }
    Write-Log "distill exit=$code（0=已达 target，1=本次未达可续跑，2=老师不在线，5=内存见底轮换）"
    Write-Log ("本轮新增 {0} 条，累计 {1}/{2}" -f ((Get-DistillDone) - $doneRoundBefore), (Get-DistillDone), $Target)

    if ($code -notin @(2, 5)) { break }
    if ($restarts -ge $maxRestarts) {
        Write-Log "FAIL: 老师连续异常/轮换 $maxRestarts 次，本窗放弃续跑"
        break
    }
    $restarts++
    $why = if ($code -eq 5) { '内存见底主动轮换' } else { '老师异常退出' }
    Write-Log "$why（第 $restarts/$maxRestarts 次），重启后续跑剩余 ${remaining}s"
    if ($teacherProc -and -not $teacherProc.HasExited) { Stop-Process -Id $teacherProc.Id -Force }
    Start-Sleep -Seconds 5
}

if ($teacherProc -and -not $KeepTeacher -and -not $teacherProc.HasExited) {
    Stop-Process -Id $teacherProc.Id -Force
    Write-Log '老师已停止'
}

$doneAfter = Get-DistillDone
$record = [ordered]@{
    ts          = (Get-Date -Format 'yyyy-MM-ddTHH:mm:ss')
    budget_s    = $BudgetSeconds
    until       = $Until
    exit        = $code
    done_before = $doneBefore
    done_after  = $doneAfter
    added       = ($doneAfter - $doneBefore)
    restarts    = $restarts
}
Add-Content -LiteralPath $runLedger -Value ($record | ConvertTo-Json -Compress) -Encoding UTF8
Write-Log ("本次新增 {0} 条，累计 {1}/{2}（老师重启 {3} 次）" -f $record.added, $doneAfter, $Target, $restarts)
exit $code
