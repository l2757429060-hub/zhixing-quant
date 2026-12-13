#!/usr/bin/env pwsh
# scripts/bootstrap.ps1 —— 克隆后一条命令开箱即跑（§13.5 第 1 条）。
#
# 做的事：校验 Python 版本 → 建/复用 .venv → 装依赖（无 requirements.txt 则跳过并记录）
#   → 首次运行生成 ops/paths.local.json → 队列缺失则从模板初始化 → clone_reset 清僵尸租约
#   → 跑核心单测 → 打印下一步。
#
# 幂等：重复运行不破坏已有 .venv / queue.json / paths.local.json。
# 用法：pwsh -File scripts/bootstrap.ps1 [-SkipTests]

[CmdletBinding()]
param(
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$RepoRoot = Split-Path -Parent $PSScriptRoot
$OpsDir = Join-Path $RepoRoot "ops"
$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"

function Write-Step([string]$msg) {
    Write-Host ("[bootstrap] {0} {1}" -f (Get-Date -Format "HH:mm:ss"), $msg)
}

# 1) 定位 / 创建虚拟环境（已存在则复用，不重建） -----------------------------
if (Test-Path $VenvPy) {
    Write-Step "复用已有 .venv：$VenvPy"
} else {
    Write-Step "未发现 .venv，开始创建..."
    $base = $null
    foreach ($cand in @("python", "py")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd) { $base = $cmd.Source; break }
    }
    if (-not $base) { throw "找不到系统 Python（python / py 均不可用），无法创建 .venv" }
    & $base -m venv (Join-Path $RepoRoot ".venv")
    if (-not $?) { throw "venv 创建失败" }
}

# 2) Python 版本校验（最低 3.10） -------------------------------------------
$ver = & $VenvPy -c "import sys; print('%d.%d.%d' % sys.version_info[:3])"
Write-Step "Python 版本：$ver"
$verTuple = & $VenvPy -c "import sys; print('%d,%d' % sys.version_info[:2])"
$major, $minor = $verTuple.Split(",")
if ([int]$major -lt 3 -or ([int]$major -eq 3 -and [int]$minor -lt 10)) {
    throw "Python $ver 低于 3.10，无法继续"
}

# 3) 装依赖（requirements.txt 缺失则记录并跳过） -----------------------------
$req = Join-Path $RepoRoot "requirements.txt"
if (Test-Path $req) {
    Write-Step "安装依赖：pip install -r requirements.txt"
    & $VenvPy -m pip install -r $req
    if (-not $?) { Write-Step "警告：pip install 未成功（可能网络不可达），后续测试可能缺依赖" }
} else {
    Write-Step "未发现 requirements.txt，跳过依赖安装"
}

# 4) 生成本地路径覆盖（首次运行；repo_root 由 paths.py 按位置推导，不写死） --
$localPaths = Join-Path $OpsDir "paths.local.json"
if (-not (Test-Path $localPaths)) {
    $defaultPaths = Join-Path $OpsDir "paths.json"
    if (Test-Path $defaultPaths) {
        Copy-Item $defaultPaths $localPaths
        Write-Step "已生成 ops/paths.local.json（从默认值派生；repo_root 由 paths.py 按位置推导）"
    } else {
        Set-Content -Path $localPaths -Value '{}' -Encoding UTF8
        Write-Step "已生成空的 ops/paths.local.json"
    }
} else {
    Write-Step "paths.local.json 已存在，保留不动"
}

# 5) 运行态账本缺失则生成空账本（q-714：queue/backlog 已不入库） --------------
# 必须用 python 写：Windows PowerShell 5.1 的 Set-Content -Encoding UTF8 会带 BOM，
# queue.py 以 utf-8 读 JSON 会直接 JSONDecodeError（2026-12-08 克隆实测 state_reset 崩）。
Write-Step "检查运行态账本（ops/queue.json / ops/backlog.json）"
& $VenvPy (Join-Path $OpsDir "runtime_ledger_policy.py") ensure
if (-not $?) { Write-Step "警告：空账本生成失败（后续 queue/dispatcher 可能起不来）" }

# 6) clone_reset：清上游僵尸 in_progress 与 pid=None 槽位（§13.5 第 3 条） --
Write-Step "运行 clone_reset（清理僵尸租约 / 槽位）"
& $VenvPy (Join-Path $OpsDir "state_reset.py") --apply
if (-not $?) { Write-Step "警告：state_reset 返回非 0" }

# 7) 核心单测 ----------------------------------------------------------------
$testRc = 0
if (-not $SkipTests) {
    Write-Step "跑核心单测：test_round / test_cycle / test_incident"
    $tests = @(
        "tests/test_round.py",
        "tests/test_cycle.py",
        "tests/test_incident.py"
    ) | ForEach-Object { Join-Path $RepoRoot $_ }
    & $VenvPy -m pytest $tests -q
    $testRc = $LASTEXITCODE
    if ($testRc -ne 0) { Write-Step "核心单测未全绿（rc=$testRc）" }
}

# 8) 下一步提示 --------------------------------------------------------------
Write-Host ""
Write-Step "完成。下一步："
Write-Host "  - 只读看供给口径：$VenvPy ops/plan.py health"
Write-Host "  - 起派工器：见 ops/README.md「统一启动」"
Write-Host "  - 每周克隆体检：$VenvPy scripts/clone_drill.py"

if ($testRc -ne 0) { exit 1 }
exit 0
