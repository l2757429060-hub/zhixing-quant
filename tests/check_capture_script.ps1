# Offline regression check for Windows PowerShell 5.1 encoding/regex compatibility.
$ErrorActionPreference = 'Stop'
$path = Join-Path $PSScriptRoot '../scripts/capture_compass_download.ps1'
$bytes = [IO.File]::ReadAllBytes($path)
if (@($bytes | Where-Object { $_ -gt 127 }).Count) { throw 'Script must be ASCII-safe.' }
$tokens = $null
$errors = $null
$ast = [Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw ($errors -join '; ') }
$conditions = @($ast.FindAll({param($node)
    $node -is [Management.Automation.Language.BinaryExpressionAst] -and
    $node.Operator -eq [Management.Automation.Language.TokenKind]::Inotmatch
}, $true))
if ($conditions.Count -ne 2) { throw 'Expected two safety guards.' }
$statusPattern = $conditions[0].Right.Value
$filterPattern = $conditions[1].Right.Value
[regex]::new($statusPattern) | Out-Null
[regex]::new($filterPattern) | Out-Null
foreach ($sample in @('Packet monitor is not running.', '\u6570\u636e\u5305\u76d1\u89c6\u5668\u6ca1\u6709\u8fd0\u884c\u3002')) {
    if ([regex]::Unescape($sample) -notmatch $statusPattern) { throw 'Stopped status rejected.' }
}
foreach ($sample in @('No filters.', '\u672a\u914d\u7f6e\u4efb\u4f55\u7b5b\u9009\u5668\u3002', '\u6ca1\u6709\u7b5b\u9009\u5668\u3002')) {
    if ([regex]::Unescape($sample) -notmatch $filterPattern) { throw 'Empty filter state rejected.' }
}
if ('Packet monitor is running.' -match $statusPattern) { throw 'Active capture accepted.' }
if ('CompassAMV0 TCP 36.248.12.10 6315' -match $filterPattern) { throw 'Existing filters accepted.' }
Write-Output "PASS: ASCII, AST, regex compilation, stopped/empty and active/nonempty guards. PowerShell $($PSVersionTable.PSVersion)"
