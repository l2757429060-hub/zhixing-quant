<#
.SYNOPSIS
  fix_pipeline_wrapper_bom.ps1 — 给 D:\Tools\run_pipeline_if_ready.ps1 补 3 字节 UTF-8 BOM（默认 dry-run）

.DESCRIPTION
  为什么需要它（q-295 / q-307）：
  * 计划任务 \AShare-DailyPipeline 用 Windows PowerShell 5.1 的 -File 启动这个包装脚本；
  * 线上脚本是 UTF-8 **无 BOM**，5.1 按 936 解码，中文紧贴收盘引号，ParseInput 报 2 个语法错，
    整文件零语句执行 → gate 日志、pipeline_scheduled 日志、归档全都不会产生；
  * 仓库副本 ops\win\run_pipeline_if_ready.ps1 正文逐字节相同、只多 BOM，是现成参照。

  本脚本只做一件事：在**确认线上正文与仓库副本逐字节一致**后，把 3 字节 BOM 写回线上。
  不改计划任务、不跑管线、不动归档。默认 dry-run，`-Apply` 才写盘。

  前置/后置校验：
  * 线上文件正文必须 == 仓库副本去掉 BOM 后的正文（不一致就 exit 3，拒绝瞎写）；
  * 线上已是 BOM 版 → exit 0 什么都不做；
  * 写前备份到 D:\Tools\logs\backup\run_pipeline_if_ready.<ts>.ps1；
  * 写后按 936 解码重跑 ParseInput，要求 0 错，并回显 gate 日志预期路径。

  退出码：0 已就绪/已修好｜2 文件缺失｜3 正文不一致（拒绝）｜4 写入后校验未通过。

.EXAMPLE
  # 先看计划（不写盘，任何人可跑）
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\fix_pipeline_wrapper_bom.ps1

.EXAMPLE
  # 真写（需要管理员/用户批准）
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\fix_pipeline_wrapper_bom.ps1 -Apply
#>
[CmdletBinding()]
param(
    [string]$Online = 'D:\Tools\run_pipeline_if_ready.ps1',
    [string]$RepoCopy = '',
    [string]$BackupDir = 'D:\Tools\logs\backup',
    [switch]$Apply
)

$ErrorActionPreference = 'Stop'
$Encoding936 = [Text.Encoding]::GetEncoding(936)
if (-not $RepoCopy) {
    $RepoCopy = Join-Path $PSScriptRoot '..\ops\win\run_pipeline_if_ready.ps1'
}

function Test-Utf8Bom([byte[]]$Bytes) {
    return ($Bytes.Length -ge 3 -and $Bytes[0] -eq 0xEF -and $Bytes[1] -eq 0xBB -and $Bytes[2] -eq 0xBF)
}

function Get-BodyBase64([byte[]]$Bytes) {
    if (Test-Utf8Bom $Bytes) {
        $body = New-Object byte[] ($Bytes.Length - 3)
        [Array]::Copy($Bytes, 3, $body, 0, $Bytes.Length - 3)
        return [Convert]::ToBase64String($body)
    }
    return [Convert]::ToBase64String($Bytes)
}

function Measure-Parse936([string]$Path) {
    $text = [IO.File]::ReadAllText($Path, $Encoding936)
    $errors = $null
    [void][System.Management.Automation.Language.Parser]::ParseInput($text, [ref]$null, [ref]$errors)
    return @($errors)
}

if (-not (Test-Path -LiteralPath $Online)) { "MISSING online: $Online"; exit 2 }
if (-not (Test-Path -LiteralPath $RepoCopy)) { "MISSING repo copy: $RepoCopy"; exit 2 }

$on = [IO.File]::ReadAllBytes($Online)
$repo = [IO.File]::ReadAllBytes($RepoCopy)
$onlineBom = Test-Utf8Bom $on
$repoBom = Test-Utf8Bom $repo

$onSha = (Get-FileHash -LiteralPath $Online -Algorithm SHA256).Hash
$repoSha = (Get-FileHash -LiteralPath $RepoCopy -Algorithm SHA256).Hash
"CHECK online  : size=$($on.Length) bom=$onlineBom sha256=$($onSha.Substring(0, 16))"
"CHECK repo    : size=$($repo.Length) bom=$repoBom sha256=$($repoSha.Substring(0, 16))"

if ((Get-BodyBase64 $on) -ne (Get-BodyBase64 $repo)) {
    "REFUSE BODY_DIFF：线上正文与仓库副本（去 BOM 后）不一致，拒绝写 BOM。请先核对有人手工改过线上。"
    exit 3
}

$preErrors = Measure-Parse936 $Online
"CHECK pre_parse936_errors=$($preErrors.Count)"
if ($preErrors.Count -gt 0) {
    foreach ($e in $preErrors) { "  - $($e.Message)" }
}

if ($onlineBom) {
    "ALREADY_BOM：线上已是 UTF-8 BOM 版，正文一致，无需修复。"
    if ($preErrors.Count -eq 0) { "OK parse936_errors=0"; exit 0 }
    "WARN 已是 BOM 但按 936 解析仍有错；这不是本脚本要修的问题（先看正文差异）。"
    exit 4
}

$timestamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$backup = Join-Path $BackupDir ("run_pipeline_if_ready.{0}.ps1" -f $timestamp)
$expectedSha = $repoSha
"EXPECT_WOULD: size=$($repo.Length) bom=True sha256=$expectedSha parse936_errors=0"
"WOULD_BACKUP: $backup"
"WOULD_WRITE_UTF8_BOM: 3 字节 0xEF 0xBB 0xBF + 现有 $($on.Length) 字节（正文不动）-> $Online"
"GATE_LOG_EXPECT: D:\Tools\logs\pipeline_gate.log（修复后由包装脚本首次 Write-Gate 生成）"

if (-not $Apply) {
    "DRY_RUN：未改任何文件。确认后加 -Apply（需用户/管理员批准写 D:\Tools）。"
    exit 0
}

if (-not (Test-Path -LiteralPath $BackupDir)) {
    New-Item -ItemType Directory -Path $BackupDir -Force | Out-Null
}
Copy-Item -LiteralPath $Online -Destination $backup -Force
"BACKUP: $backup"

$bom = (New-Object System.Text.UTF8Encoding($true)).GetPreamble()
$withBom = New-Object byte[] ($bom.Length + $on.Length)
[Array]::Copy($bom, 0, $withBom, 0, $bom.Length)
[Array]::Copy($on, 0, $withBom, $bom.Length, $on.Length)
[IO.File]::WriteAllBytes($Online, $withBom)

$now = [IO.File]::ReadAllBytes($Online)
$postErrors = Measure-Parse936 $Online
"VERIFY size=$($now.Length) bom=$(Test-Utf8Bom $now) body_same=$((Get-BodyBase64 $now) -eq (Get-BodyBase64 $on)) parse936_errors=$($postErrors.Count)"
if ((Test-Utf8Bom $now) -and $postErrors.Count -eq 0) {
    "APPLIED：线上已补 BOM 且解析 0 错。今晚任务应能写出 gate 行；验收：$Online 的 hash=$((Get-FileHash -LiteralPath $Online -Algorithm SHA256).Hash.Substring(0, 16))"
    exit 0
}
"FAILED：写入后校验未过（bom=$(Test-Utf8Bom $now) parse936_errors=$($postErrors.Count)），回滚：Copy-Item '$backup' '$Online' -Force"
exit 4
