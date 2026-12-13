#Requires -Version 5.1
<#
.SYNOPSIS
    测试提速入口：日常改动走并行快速车道，收工走全量。

.DESCRIPTION
    背景（2026-12-07 实测）：全量 7187 个用例，光收集就 41s，串行跑一次十几分钟，
    导致每次改一行都要等很久，实际降低了验证频率。
    本脚本把三条提速手段固定下来：
      1) pytest-xdist 多进程并行（-n 12，本机 16 逻辑核实测最优点）
      2) 标记分层：slow（重型）/ live（依赖真实仓库存量状态）/ serial（必须独占）
         默认都不进快速车道，-Full 全量串行照跑，覆盖不丢
      3) --lf / -k / 目录定向，改哪跑哪

.PARAMETER Path
    只跑指定路径，如 tests\test_queue.py 或 tests\test_queue.py::test_claim

.PARAMETER Full
    全量串行（收工/发布前用）。等价于不带 -n、不跳 slow。

.PARAMETER Last
    只重跑上次失败的用例（--lf）。

.PARAMETER Parallel
    并行进程数，默认 12。这是本机（i7-10700K，8 物理核 / 16 线程）实测最优：
    542 用例下串行 42.3s、-n 8 16.4s、-n 12 15.9s(CPU 91.6%)、-n 16 16.8s、-n 24 21.7s。
    超线程再往上开只是抢同一套执行单元，反而变慢，所以默认锁 12：
    机器换代后按 scripts\test_fast.ps1 -Bench 重测取值，不要凭核数拍脑袋。

.EXAMPLE
    .\scripts\test_fast.ps1
    并行跑全部非 slow 用例

.EXAMPLE
    .\scripts\test_fast.ps1 -Path tests\test_queue.py -Last
    只重跑 test_queue 上次失败的用例

.EXAMPLE
    .\scripts\test_fast.ps1 -Full
    全量串行，作为收工证据
#>
[CmdletBinding()]
param(
    [string]$Path,
    [switch]$Full,
    [switch]$Last,
    [string]$Parallel = '12',
    [switch]$Bench
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
    throw "找不到虚拟环境解释器：$py"
}

$args = @('-m', 'pytest')

if ($Bench) {
    # 换机器 / 换依赖后重测最优点：串行基线 + 若干并行度，输出耗时与 CPU 均值。
    # 只跑一个代表性切片（不用全量），几十秒内出结论。
    $benchFiles = @(
        'tests\test_dispatcher.py', 'tests\test_queue.py', 'tests\test_plan.py',
        'tests\test_push_guard.py', 'tests\test_gitlock.py', 'tests\test_forward_ledger.py',
        'tests\test_distill_batch.py', 'tests\test_round.py'
    )
    $cores = [Environment]::ProcessorCount
    $phys = (Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum
    Write-Host ("[bench] 逻辑核 {0}｜物理核 {1}｜默认推荐 {2}" -f $cores, $phys, [math]::Min($cores, [int]($phys * 1.5)))
    $cands = @(@{n = '串行'; a = @() })
    foreach ($n in @([int]($phys * 1.5), $phys * 2, $phys, [int]($phys * 3))) {
        if ($n -ge 2) { $cands += @{ n = "-n $n"; a = @('-n', "$n") } }
    }
    Push-Location $repo
    try {
        foreach ($c in $cands) {
            $job = Start-Job -ScriptBlock {
                while ($true) {
                    try { (Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 1).CounterSamples[0].CookedValue }
                    catch { 0 }
                }
            }
            $sw = [Diagnostics.Stopwatch]::StartNew()
            $out = & $py -m pytest @benchFiles -q --tb=no @($c.a) 2>&1 | Select-Object -Last 1
            $sw.Stop()
            Stop-Job $job -ErrorAction SilentlyContinue
            $cpu = Receive-Job $job -ErrorAction SilentlyContinue | Where-Object { $_ -gt 0 }
            Remove-Job $job -Force -ErrorAction SilentlyContinue
            $avg = if ($cpu) { [math]::Round(($cpu | Measure-Object -Average).Average, 1) } else { 'n/a' }
            Write-Host ("{0,-8} 耗时 {1,6:N1}s  CPU均值 {2}%  | {3}" -f `
                $c.n, $sw.Elapsed.TotalSeconds, $avg, ($out -replace '\s+', ' '))
        }
    }
    finally { Pop-Location }
    exit 0
}

if ($Full) {
    # 全量串行：保留 multiprocessing 类用例的确定性，作为发布门证据
    $args += @('-v', '--durations=20')
} else {
    $args += @('-q', '--durations=15', '-m', 'not slow and not live and not serial')
    if ($Last) { $args += '--lf' }
    $args += @('-n', $Parallel)
}

if ($Path) { $args += $Path }

Push-Location $repo
try {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $py @args
    $rc = $LASTEXITCODE
    $sw.Stop()
    Write-Host ("[test_fast] 退出码 {0}｜耗时 {1:N1}s｜模式 {2}" -f `
        $rc, $sw.Elapsed.TotalSeconds, $(if ($Full) { '全量串行' } else { "并行 -n $Parallel 跳过 slow" }))
    exit $rc
}
finally {
    Pop-Location
}
