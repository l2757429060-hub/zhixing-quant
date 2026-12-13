# 启动通宵因子挖掘循环（后台）
# 默认运行到次日 07:30；日志在 data/logs/overnight_*.log
$ErrorActionPreference = "Stop"
$Root = "D:\Projects\a-share-quant-selector"
$Python = Join-Path $Root ".venv\Scripts\python.exe"
$LogDir = Join-Path $Root "data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Stamp = Get-Date -Format "yyyyMMdd_HHmm"
$Out = Join-Path $LogDir "overnight_$Stamp.out.log"
$Err = Join-Path $LogDir "overnight_$Stamp.err.log"

$proc = Start-Process -FilePath $Python `
  -ArgumentList "-m", "overnight.optimize", "--until", "07:30", "--max-iterations", "1500", "--stocks", "120", "--top-n", "10", "--sleep", "1" `
  -WorkingDirectory $Root `
  -RedirectStandardOutput $Out `
  -RedirectStandardError $Err `
  -WindowStyle Hidden `
  -PassThru

"pid=$($proc.Id) out=$Out err=$Err"
