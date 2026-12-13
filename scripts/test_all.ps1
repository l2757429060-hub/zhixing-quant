<#
.SYNOPSIS
    一条命令跑全量单测，输出可判读摘要，并把"已知环境失败"与"真实失败"分开。

.DESCRIPTION
    统一入口，避免每个人各写一套 pytest 参数，也避免在仓库根裸跑 pytest
    误收集到需要网络/图形环境的脚本（见 pytest.ini 的 testpaths）。

    行为：
      - 固定使用仓库自带 .venv 的解释器，不受当前 PATH 影响。
      - 默认 -q 简洁模式；-Verbose 透传 -vv。
      - -Filter 透传给 pytest -k，用于只跑一个包。
      - -FailFast 透传 -x。
      - 结束打印：通过/失败/错误/跳过数、耗时、已知环境失败、真实失败、退出码。
      - 退出码：0 = 全通过或只剩已知环境失败；1 = 存在真实失败；2 = 环境不满足。

    已知环境失败（KNOWN）是**用例夹具与真实数据/构造签名不一致**导致的，
    与本次改动无关；它们必须逐条写明原因，不允许笼统写成"已知问题"。
    真实失败（REAL）一律不得放进 KNOWN 名单。

.EXAMPLE
    .\scripts\test_all.ps1
    .\scripts\test_all.ps1 -Filter supervisor
    .\scripts\test_all.ps1 -Filter "model or oos" -Verbose
#>
[CmdletBinding()]
param(
    [string]$Filter = '',
    [switch]$FailFast
)

$ErrorActionPreference = 'Stop'

# 已知环境失败：匹配 "文件::用例" 的子串 -> 原因。
# 豁免表已清空：原先豁免的 3 条用例已逐条修复（夹具契约 / 构造签名 / 预检边界），
# 不再依赖豁免通过；后续真实失败一律不得放入此表，必须回到代码修复。
$KnownFailures = [ordered]@{}

$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $python)) {
    Write-Host "[test_all] 找不到解释器：$python" -ForegroundColor Red
    exit 2
}
if (-not (Test-Path -LiteralPath (Join-Path $repo 'pytest.ini'))) {
    Write-Host "[test_all] 找不到 pytest.ini，拒绝在未配置的仓库外运行" -ForegroundColor Red
    exit 2
}

$pytestArgs = @('-m', 'pytest', 'tests', '-q')
if ($VerbosePreference -eq 'Continue') { $pytestArgs[-1] = '-vv' }
if ($Filter) { $pytestArgs += @('-k', $Filter) }
if ($FailFast) { $pytestArgs += @('-x') }

Push-Location $repo
$sw = [System.Diagnostics.Stopwatch]::StartNew()
Write-Host ("[test_all] {0} {1}" -f $python, ($pytestArgs -join ' ')) -ForegroundColor Cyan
$output = & $python @pytestArgs 2>&1
$code = $LASTEXITCODE
$sw.Stop()
Pop-Location

$output | ForEach-Object { $_ }

$text = ($output | Out-String)
$summary = ($text -split "`n" | Where-Object { $_ -match '\d+ (passed|failed|error|skipped)' } | Select-Object -Last 1)

Write-Host ''
Write-Host ('[test_all] 耗时 {0:N1}s' -f $sw.Elapsed.TotalSeconds) -ForegroundColor Cyan
if ($summary) { Write-Host ("[test_all] " + $summary.Trim()) }
else { Write-Host '[test_all] 未能解析出统计行，请看上面原始输出' -ForegroundColor Yellow }

# 只认 pytest 的用例行（形如 "FAILED tests/x.py::test_y - ..."），
# 不把用例里打印的 "ERROR pipeline.preflight:..." 日志误判成失败。
$failedLines = @(($text -split "`n") | Where-Object { $_ -match '^(FAILED|ERROR) .*\.py::' } | ForEach-Object { $_.Trim() })

$known = @()
$real = @()
foreach ($line in $failedLines) {
    $hit = $null
    foreach ($pattern in $KnownFailures.Keys) {
        if ($line.Contains($pattern)) { $hit = $pattern; break }
    }
    if ($hit) { $known += [pscustomobject]@{ Line = $line; Why = $KnownFailures[$hit] } }
    else { $real += $line }
}

if ($known.Count -gt 0) {
    Write-Host ''
    Write-Host ("[test_all] 已知环境失败 {0} 条（不计入回归判定）：" -f $known.Count) -ForegroundColor Yellow
    foreach ($k in $known) {
        Write-Host ('  - ' + $k.Line) -ForegroundColor Yellow
        Write-Host ('    原因：' + $k.Why) -ForegroundColor DarkYellow
    }
}

if ($real.Count -gt 0) {
    Write-Host ''
    Write-Host ("[test_all] 真实失败 {0} 条（必须修）：" -f $real.Count) -ForegroundColor Red
    foreach ($r in $real) { Write-Host ('  - ' + $r) -ForegroundColor Red }
    Write-Host '[test_all] 结论：FAIL' -ForegroundColor Red
    exit 1
}

if ($failedLines.Count -eq 0 -and $code -ne 0) {
    # pytest 自身异常退出（收集错误等），不掩盖
    Write-Host '[test_all] 结论：FAIL（pytest 非零退出且未解析到失败用例）' -ForegroundColor Red
    exit 1
}

if ($known.Count -gt 0) {
    Write-Host '[test_all] 结论：PASS（仅剩已知环境失败）' -ForegroundColor Green
} else {
    Write-Host '[test_all] 结论：PASS' -ForegroundColor Green
}
exit 0
