# ops/patrol.ps1 — 保底巡查的入口（给计划任务 AStock-Patrol 每 3 小时调一次）
# 只做三件事：切到仓库、跑 patrol.py、把输出追加到日志。
$root = "D:\Projects\a-share-quant-selector"
Set-Location $root
& "$root\.venv\Scripts\python.exe" "$root\ops\patrol.py" *>> "$root\data\logs\patrol_stdout.log"
exit $LASTEXITCODE
