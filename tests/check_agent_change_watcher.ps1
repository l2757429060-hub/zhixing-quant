[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$script = Join-Path $PSScriptRoot '..\scripts\watch_agent_changes.ps1'
$text = Get-Content -LiteralPath $script -Raw
if ($text -notmatch 'FileSystemWatcher') { throw 'missing FileSystemWatcher' }
if ($text -notmatch 'IncludeSubdirectories\s*=\s*\$true') { throw 'not recursive' }
if ($text -notmatch 'agent_change_log\.md') { throw 'missing unified log path' }
if ($text -notmatch 'DebounceMilliseconds') { throw 'missing debounce' }
if ($text -notmatch 'Mutex') { throw 'missing concurrent append protection' }
$temp = Join-Path ([IO.Path]::GetTempPath()) ('agent-watch-check-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $script -Root $temp -LogPath (Join-Path $temp 'audit.md') -Once
    if (-not (Test-Path (Join-Path $temp 'audit.md'))) { throw 'once mode did not write log' }
} finally { Remove-Item -LiteralPath $temp -Recurse -Force -ErrorAction SilentlyContinue }
Write-Output 'PASS agent change watcher static and once-mode checks'
