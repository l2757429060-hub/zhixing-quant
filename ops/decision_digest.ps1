# 每晚 22:00「待你拍板」汇报（AStock-Decision-Digest 调用）
# 用户 2026-12-07 要求：每天 22:00 把需要他拍板的事摆出来。
$ErrorActionPreference = "Continue"
$root = "D:\Projects\a-share-quant-selector"
$py = Join-Path $root ".venv\Scripts\python.exe"
$logDir = Join-Path $root "data\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir ("decision_digest_" + (Get-Date -Format "yyyyMMdd") + ".log")

Push-Location $root
try {
    & $py "ops\decision_digest.py" --push *>> $log
    $rc = $LASTEXITCODE
} finally {
    Pop-Location
}
Write-Output ("decision_digest rc=" + $rc + " log=" + $log)
exit $rc
