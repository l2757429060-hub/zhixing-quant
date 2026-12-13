# 启动 Qwen3.5-4B LoRA 本地服务（端口 8082）
# 运行前确认没有其他进程占用 8082；4B 4-bit 约占 4GB 显存。
$ErrorActionPreference = "Stop"
$Root = "D:\Projects\a-share-quant-selector"
$Python = Join-Path $Root ".venv-qwen\Scripts\python.exe"
$LogDir = Join-Path $Root "data\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "qwen35_lora_server.log"

Start-Process -FilePath $Python `
  -ArgumentList "-m", "qwen_tuning.serve", "--model", "D:\Models\Qwen3.5-4B", "--adapter", "data\models\qwen_tuning\qwen35_4b_lora", "--port", "8082" `
  -WorkingDirectory $Root `
  -RedirectStandardOutput $Log `
  -RedirectStandardError (Join-Path $LogDir "qwen35_lora_server.err.log") `
  -WindowStyle Hidden

Write-Host "Qwen 4B LoRA 服务启动中，日志：$Log"
