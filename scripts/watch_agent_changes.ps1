[CmdletBinding()]
param(
    [string]$Root = '',
    [string]$LogPath = '',
    [int]$DebounceMilliseconds = 800,
    [switch]$Once
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not $Root) { $Root = Split-Path -Parent $PSScriptRoot }

$rootPath = [IO.Path]::GetFullPath($Root).TrimEnd('\')
if (-not $LogPath) { $LogPath = Join-Path $rootPath 'reports\agent_change_log.md' }
$logPath = [IO.Path]::GetFullPath($LogPath)
$logDir = Split-Path -Parent $logPath
if (-not (Test-Path -LiteralPath $rootPath -PathType Container)) { throw "Workspace not found: $rootPath" }
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$watchMutex = New-Object Threading.Mutex($false, 'AgentChangeWatcherMutex')
if (-not $watchMutex.WaitOne(0)) {
    Write-Output "WATCHER_ALREADY_RUNNING: $rootPath"
    exit 0
}

$ignored = @(
    '\\.git\\', '\\.venv\\', '\\.cache\\', '\\__pycache__\\', '\\node_modules\\',
    '\\reports\\agent_change_log\\.md$', '\\reports\\pytest_', '\\.pytest_cache\\'
)
function Is-Ignored([string]$path) {
    $full = [IO.Path]::GetFullPath($path)
    foreach ($pattern in $ignored) { if ($full -match $pattern) { return $true } }
    return $false
}
function Relative-Path([string]$path) {
    $full = [IO.Path]::GetFullPath($path)
    if ($full.StartsWith($rootPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
        return $full.Substring($rootPath.Length + 1).Replace('\','/')
    }
    return $full.Replace('\','/')
}
function Append-Change([string]$action, [string]$path) {
    if (Is-Ignored $path) { return }
    $relative = Relative-Path $path
    $stamp = [DateTimeOffset]::Now.ToString('yyyy-MM-ddTHH:mm:sszzz')
    $line = "`n### $stamp`n- 事件：`fileWatcher/$action``；工具：`external-agent-or-editor``n- 文件：`$relative``n- 状态：文件系统检测到变更；请在任务完成后补充验证结果。`n"
    $mutex = New-Object Threading.Mutex($false, 'AgentChangeLogMutex')
    try {
        if ($mutex.WaitOne(3000)) { [IO.File]::AppendAllText($logPath, $line, [Text.UTF8Encoding]::new($false)) }
    } finally {
        try { $mutex.ReleaseMutex() } catch {}
        $mutex.Dispose()
    }
}

if ($Once) {
    Append-Change 'manual-check' $rootPath
    try { $watchMutex.ReleaseMutex() } catch {}
    $watchMutex.Dispose()
    exit 0
}

$watcher = New-Object IO.FileSystemWatcher
$watcher.Path = $rootPath
$watcher.Filter = '*'
$watcher.IncludeSubdirectories = $true
$watcher.NotifyFilter = [IO.NotifyFilters]'FileName, LastWrite, Size, CreationTime'
$watcher.InternalBufferSize = 65536
$watcher.EnableRaisingEvents = $true

$state = @{}
$handler = {
    $eventArgs = $Event.SourceEventArgs
    $path = if ($eventArgs.ChangeType -eq [IO.WatcherChangeTypes]::Renamed) { $eventArgs.FullPath } else { $eventArgs.FullPath }
    if (Is-Ignored $path) { return }
    $key = "$($eventArgs.ChangeType)|$path"
    $now = [DateTime]::UtcNow
    if ($state.ContainsKey($key) -and (($now - $state[$key]).TotalMilliseconds -lt $DebounceMilliseconds)) { return }
    $state[$key] = $now
    Append-Change ([string]$eventArgs.ChangeType) $path
}

$subscriptions = @(
    Register-ObjectEvent $watcher Changed -Action $handler,
    Register-ObjectEvent $watcher Created -Action $handler,
    Register-ObjectEvent $watcher Deleted -Action $handler,
    Register-ObjectEvent $watcher Renamed -Action $handler
)
Write-Output "WATCHING: $rootPath"
Write-Output "LOG: $logPath"
Write-Output "Press Ctrl+C to stop."
try {
    while ($true) { Wait-Event -Timeout 5 | Out-Null }
} finally {
    $subscriptions | ForEach-Object { Unregister-Event -SubscriptionId $_.Id -ErrorAction SilentlyContinue }
    $watcher.EnableRaisingEvents = $false
    $watcher.Dispose()
    try { $watchMutex.ReleaseMutex() } catch {}
    $watchMutex.Dispose()
}
