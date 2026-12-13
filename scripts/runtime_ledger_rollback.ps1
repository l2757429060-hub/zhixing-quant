#!/usr/bin/env pwsh
# scripts/runtime_ledger_rollback.ps1 —— q-714 回滚脚本：把运行态账本重新入库。
#
# 背景：2026-12-08 起 ops/queue.json、ops/backlog.json 改为「git rm --cached + .gitignore」，
# 克隆后由 scripts/bootstrap.ps1 生成空账本。如果这个决定要撤回（例如另一台机器确实
# 需要靠 clone 拿到完整队列状态），跑本脚本即可：
#   1) 删掉 .gitignore 里的「运行态调度账本（q-714）」标记块；
#   2) `git add` 两份账本，恢复跟踪（工作区文件原样保留）。
#
# 多路并行时会拿 git 写锁（ops/gitlock.py），做完立刻释放；-DryRun 只演练不动文件。
#
# 用法：pwsh -File scripts/runtime_ledger_rollback.ps1 [-DryRun]

[CmdletBinding()]
param(
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) { $Py = "python" }
$Policy = Join-Path $RepoRoot "ops\runtime_ledger_policy.py"
$GitLock = Join-Path $RepoRoot "ops\gitlock.py"

$lockHeld = $false
if (-not $DryRun) {
    & $Py $GitLock acquire --wait 600 --by "rollback:q-714"
    if ($LASTEXITCODE -eq 0) { $lockHeld = $true }
    else { Write-Host "[rollback] 未拿到 git 写锁（rc=$LASTEXITCODE），中止以免撞 .git/index.lock"; exit 1 }
}

try {
    if ($DryRun) {
        & $Py $Policy rollback
    } else {
        & $Py $Policy rollback --apply
    }
    $rc = $LASTEXITCODE
} finally {
    if ($lockHeld) { & $Py $GitLock release --by "rollback:q-714" | Out-Null }
}

if ($rc -ne 0) { Write-Host "[rollback] 失败 rc=$rc"; exit $rc }
Write-Host "[rollback] 完成：.gitignore 标记块已移除，queue/backlog 已重新入库（未提交，按需 commit）"
exit 0
