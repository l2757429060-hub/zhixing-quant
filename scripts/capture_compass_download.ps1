# Run in a user-approved elevated PowerShell. Never upload raw captures.
param([ValidateRange(30,600)][int]$Seconds = 600)
$ErrorActionPreference = 'Stop'
# pktmon on Win11 emits UTF-8 while the default console decodes GBK; force UTF-8 decoding.
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
# Recover text whose UTF-8 bytes were mis-decoded as GBK, as an extra matching variant.
# Strict UTF-8 decoding guarantees the transform only succeeds for real mojibake;
# decoding proper text this way throws, so normal output is returned unchanged.
function Repair-Encoding {
    param([string]$Text)
    try {
        $gbk = [System.Text.Encoding]::GetEncoding(936)
        $utf8Strict = [System.Text.Encoding]::GetEncoding('utf-8',
            [System.Text.EncoderFallback]::ExceptionFallback,
            [System.Text.DecoderFallback]::ExceptionFallback)
        $recovered = $utf8Strict.GetString($gbk.GetBytes($Text))
        if ($recovered -and $recovered -ne $Text) { return ($Text + "`n" + $recovered) }
    } catch { }
    return $Text
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this script in Administrator PowerShell.'
}
function Invoke-PktMon {
    param([string[]]$Arguments)
    $result = & pktmon @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) { throw ($result -join "`n") }
    return ($result -join "`n")
}
$status = Repair-Encoding (Invoke-PktMon -Arguments @('status'))
if ($status -notmatch '\u6ca1\u6709\u8fd0\u884c|\u672a\u8fd0\u884c|not running') { throw "Existing or unknown capture state: $status" }
$filters = Repair-Encoding (Invoke-PktMon -Arguments @('filter','list'))
if ($filters -notmatch '(?i)no (packet )?filters|(?m)^\s*\u65e0[\u3002.]?\s*$|\u6ca1\u6709.*\u7b5b\u9009\u5668|\u65e0.*\u7b5b\u9009\u5668|\u672a.*\u7b5b\u9009\u5668|\u6ca1\u6709.*\u8fc7\u6ee4\u5668|\u672a.*\u8fc7\u6ee4\u5668|none') {
    throw "Existing or unrecognized filters; nothing changed. Please share this output: $filters"
}
$targets = @(
    @('36.248.12.10','6315'), @('36.248.12.17','6351'),
    @('36.248.12.20','5409'), @('36.248.12.16','6325')
)
$folder = Join-Path $PSScriptRoot ('../reports/compass_network/capture_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $folder | Out-Null
$folder = (Resolve-Path -LiteralPath $folder).Path
$etl = Join-Path $folder 'download.etl'
$pcap = Join-Path $folder 'download.pcapng'
$started = $false
$stopped = $false
$ownedFilterState = $null
try {
    for ($i=0; $i -lt $targets.Count; $i++) {
        Invoke-PktMon -Arguments @('filter','add',"CompassAMV$i",'-t','TCP','-i',$targets[$i][0],'-p',$targets[$i][1]) | Out-Host
        $ownedFilterState = Invoke-PktMon -Arguments @('filter','list')
    }
    Invoke-PktMon -Arguments @('start','--capture','--comp','nics','--pkt-size','0',
        '--file-name',$etl,'--file-size','256','--log-mode','circular') | Out-Host
    $started = $true
    Write-Host 'CAPTURE STARTED. Now run Compass historical-data download. Do not log in or trade during capture.'
    Write-Host "Auto-stop after $Seconds seconds. Raw payload may contain session data: keep files local."
    Write-Host 'Maximum 256 MB circular log: if full, oldest packets are overwritten.'
    for ($elapsed=0; $elapsed -lt $Seconds; $elapsed++) { Start-Sleep -Seconds 1 }
}
finally {
    if ($started) {
        try {
            Invoke-PktMon -Arguments @('stop') | Out-Host
            $stopped = $true
        } catch { Write-Warning "Could not stop capture. Run pktmon stop manually. $_" }
    }
    if ($null -ne $ownedFilterState) {
        try {
            $currentFilters = Invoke-PktMon -Arguments @('filter','list')
            if ($currentFilters -eq $ownedFilterState -and (-not $started -or $stopped)) {
                Invoke-PktMon -Arguments @('filter','remove') | Out-Host
            } else { Write-Warning 'Filter state changed or capture still active; filters left untouched.' }
        } catch { Write-Warning "Filter cleanup requires review: $_" }
    }
}
if ($stopped -and (Test-Path -LiteralPath $etl)) {
    Invoke-PktMon -Arguments @('etl2pcap',$etl,'--out',$pcap) | Out-Host
    Write-Host "FINISHED: $pcap"
} else { throw 'No completed capture. Do not treat this run as successful.' }
