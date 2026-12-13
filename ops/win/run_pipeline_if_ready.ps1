$ErrorActionPreference = 'Continue'
$proj = 'D:\Projects\a-share-quant-selector'
$log  = 'D:\Tools\logs\pipeline_gate.log'
if (-not (Test-Path 'D:\Tools\logs')) { New-Item -ItemType Directory -Path 'D:\Tools\logs' -Force | Out-Null }
function Write-Gate($msg) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $msg" | Add-Content -Path $log -Encoding utf8
}

# 1) Full-history init still running -> avoid concurrent CSV writes / update contention
$initProcs = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -match 'main\.py\s+init' })
if ($initProcs.Count -gt 0) {
    Write-Gate ("init 正在运行 PID={0}，本次盘后管线跳过" -f (($initProcs.ProcessId) -join ','))
    exit 0
}

# 2) Coverage gate: data_quality expects 4500-6000 CSVs; do not run selection on a partial universe
$csvCount = @(Get-ChildItem (Join-Path $proj 'data') -Recurse -Filter *.csv -ErrorAction SilentlyContinue).Count
if ($csvCount -lt 4500) {
    Write-Gate "CSV 覆盖=$csvCount (<4500)，全市场数据未补齐，跳过选股（不触发管线门禁告警）"
    exit 0
}

# 3) Ready -> run the real after-close pipeline (it also self-checks trading day / hour>=16)
Write-Gate "CSV 覆盖=$csvCount，启动 daily_pipeline.bat"
& cmd.exe /c (Join-Path $proj 'daily_pipeline.bat')
Write-Gate "daily_pipeline.bat 退出码=$LASTEXITCODE"
