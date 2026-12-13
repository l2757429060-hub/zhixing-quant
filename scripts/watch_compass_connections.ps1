# Only connection metadata for the verified Compass executable. No packet payloads.
param(
    [ValidateRange(1,600)][int]$Seconds = 60,
    [string]$OutputDirectory = "$PSScriptRoot/../reports/compass_network"
)
$ErrorActionPreference = 'Stop'
$expectedExe = 'D:\Compass\WavMain\WavMain.exe'
$observed = @{}
$deadline = [DateTime]::UtcNow.AddSeconds($Seconds)
do {
    $targets = @(Get-Process -Name WavMain -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -eq $expectedExe })
    foreach ($target in $targets) {
        $connections = @(Get-NetTCPConnection -OwningProcess $target.Id -ErrorAction SilentlyContinue)
        foreach ($connection in $connections) {
            if ($connection.State -eq 'Listen' -or $connection.RemotePort -eq 0) { continue }
            $key = '{0}|{1}|{2}|{3}' -f $target.Id,$connection.LocalPort,$connection.RemoteAddress,$connection.RemotePort
            if (-not $observed.ContainsKey($key)) {
                $observed[$key] = [ordered]@{
                    first_seen_utc = [DateTime]::UtcNow.ToString('o')
                    pid = $target.Id
                    local_port = $connection.LocalPort
                    remote_address = $connection.RemoteAddress
                    remote_port = $connection.RemotePort
                    state = [string]$connection.State
                }
            }
        }
    }
    Start-Sleep -Milliseconds 500
} while ([DateTime]::UtcNow -lt $deadline)
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$destination = Join-Path $OutputDirectory ('connections_' + [guid]::NewGuid().ToString('N') + '.json')
$report = [ordered]@{
    status = $(if ($observed.Count -gt 0) { 'endpoints_observed' } else { 'no_endpoints_observed' })
    executable = $expectedExe
    payload_captured = $false
    connections = @($observed.Values)
    limitation = 'TCP endpoint discovery only; not an API or protocol capture. No endpoints is not proof of no network access.'
}
$report | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $destination -Encoding utf8
Write-Output $destination
