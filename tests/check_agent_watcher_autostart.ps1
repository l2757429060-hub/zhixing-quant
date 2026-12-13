[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$hook = Get-Content -LiteralPath (Join-Path $PSScriptRoot '..\.cursor\hooks.json') -Raw | ConvertFrom-Json
if (-not $hook.hooks.sessionStart) { throw 'sessionStart hook missing' }
$start = Join-Path $PSScriptRoot '..\scripts\start_agent_change_watcher.ps1'
if (-not (Test-Path -LiteralPath $start -PathType Leaf)) { throw 'autostart script missing' }
$watch = Join-Path $PSScriptRoot '..\scripts\watch_agent_changes.ps1'
$text = Get-Content -LiteralPath $watch -Raw
if ($text -notmatch 'AgentChangeWatcherMutex') { throw 'watcher duplicate guard missing' }
Write-Output 'PASS watcher autostart and duplicate guard checks'
