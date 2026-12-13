[CmdletBinding()]
param(
    [string]$Root = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $Root) { $Root = Split-Path -Parent $PSScriptRoot }
$rootPath = [IO.Path]::GetFullPath($Root).TrimEnd('\')
$watcher = Join-Path $rootPath 'scripts\watch_agent_changes.ps1'
if (-not (Test-Path -LiteralPath $watcher -PathType Leaf)) { throw "Watcher not found: $watcher" }
$args = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-WindowStyle', 'Hidden',
         '-File', $watcher, '-Root', $rootPath)
Start-Process -FilePath 'powershell.exe' -ArgumentList $args -WorkingDirectory $rootPath -WindowStyle Hidden | Out-Null
Write-Output (@{status='watcher_start_requested'; root=$rootPath} | ConvertTo-Json -Compress)
