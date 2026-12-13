# 夜间训练窗口 shim（2026-12-06 起）
#
# 判断与控制全部搬到 ops/jobs/night_train.py：窗口判定、按需门控、模式选择、预检、
# 加载闸门、解除/恢复暂停、有界训练、收尾哨兵都在那一个文件里。本脚本只负责把
# PowerShell 参数翻译成命令行参数，保持计划任务 AStock-Qwen-NightTrain（每天 02:00
# -File 本脚本）的触发方式、参数与退出码语义不变。
#
# 参数（语义不变）：
#   -ReplaySet / -RegressionOnly   强制 12 轮回放集 / 8 轮回归
#   -IfDue                         仅当 ops/queue.py due 含 modeltrain 时才跑
#   -PreflightOnly                 只跑预检（0 通过 / 1 阻断）
#   -Validate / -DryRun            自检干跑（-DryRun 保持旧语义 = -Validate）
# 想预览完整动作清单用：python -m ops.jobs.night_train --dry-run
param(
    [switch]$ReplaySet,
    [switch]$RegressionOnly,
    [switch]$IfDue,
    [switch]$PreflightOnly,
    [switch]$Validate,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

# 计划任务 WorkingDirectory 为空，先兜底切到仓库根，否则相对路径落到 System32。
$root = "D:\Projects\a-share-quant-selector"
Set-Location $root

# 本机到 HF Hub 不可达：transformers 5.x 默认要拉 kernels-community 内核包。
$env:USE_HUB_KERNELS = "NO"

$py = Join-Path $root ".venv\Scripts\python.exe"
$cli = @("-m", "ops.jobs.night_train")
if ($ReplaySet) { $cli += "--replay-set" }
if ($RegressionOnly) { $cli += "--regression-only" }
if ($IfDue) { $cli += "--if-due" }
if ($PreflightOnly) { $cli += "--preflight-only" }
if ($Validate -or $DryRun) { $cli += "--validate" }

& $py @cli
exit $LASTEXITCODE
