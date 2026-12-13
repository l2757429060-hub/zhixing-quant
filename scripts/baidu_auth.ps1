# 百度网盘授权（交互式，密钥不经过聊天/日志）
# 用法：在可见终端里运行  pwsh -File scripts\baidu_auth.ps1
# 前置：去 https://pan.baidu.com/union/console/applist 创建应用，拿 App Key / Secret Key
#      应用设置里的回调地址用默认 oob 即可（无需配置）
# 授权成功后 token 落到 %USERPROFILE%\.baidupan-cli\config.json，后续 baidupan-cli 自动读取

$ErrorActionPreference = 'Stop'

# 定位 CLI：优先 PATH，其次 npm 用户全局目录（PATH 未刷新时的常见情况）
$cliCmd = $null
$onPath = Get-Command baidupan-cli -ErrorAction SilentlyContinue
if ($onPath) {
    $cliCmd = $onPath.Source
} else {
    $fallback = Join-Path $env:APPDATA 'npm\baidupan-cli.cmd'
    if (Test-Path -LiteralPath $fallback) { $cliCmd = $fallback }
}
if (-not $cliCmd) {
    Write-Host "未找到 baidupan-cli，先装（用系统 Node，不要用沙箱里的 npm）：" -ForegroundColor Red
    Write-Host '  & "C:\Program Files\nodejs\npm.cmd" install -g baidupan-cli' -ForegroundColor Yellow
    exit 1
}
Write-Host "使用 CLI：$cliCmd" -ForegroundColor DarkGray

Write-Host "=== 百度网盘授权 ===" -ForegroundColor Cyan
Write-Host "1) 打开 https://pan.baidu.com/union/console/applist 创建应用（免费）" -ForegroundColor Gray
Write-Host "2) 拿到 App Key / Secret Key，下面输入（不会写进任何日志）" -ForegroundColor Gray
Write-Host ""

$appKey = Read-Host "App Key"
if ([string]::IsNullOrWhiteSpace($appKey)) { Write-Host "App Key 为空，退出" -ForegroundColor Red; exit 1 }

$secSecure = Read-Host "Secret Key" -AsSecureString
$bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secSecure)
try {
    $secretKey = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
}
if ([string]::IsNullOrWhiteSpace($secretKey)) { Write-Host "Secret Key 为空，退出" -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "接下来会打开浏览器让你授权，授权后把地址栏里的 code 参数值粘回来。" -ForegroundColor Yellow
Write-Host ""

& baidupan-cli auth -k $appKey -s $secretKey

$rc = $LASTEXITCODE
$cfg = Join-Path $env:USERPROFILE '.baidupan-cli\config.json'
if ($rc -eq 0 -and (Test-Path $cfg)) {
    Write-Host ""
    Write-Host "授权成功，凭据已保存到：$cfg" -ForegroundColor Green
    Write-Host "验证：baidupan-cli list /" -ForegroundColor Gray
    # 只给当前用户读写，避免同机其他账号读走 token
    try {
        & icacls $cfg /inheritance:r /grant:r "$($env:USERNAME):(F)" 2>&1 | Out-Null
        Write-Host "已收紧该文件权限为仅当前用户可读写。" -ForegroundColor Gray
    } catch {
        Write-Host "权限收紧失败（不影响使用，建议手动检查）：$cfg" -ForegroundColor Yellow
    }
} else {
    Write-Host ""
    Write-Host "授权未完成（rc=$rc）。常见原因：App Key/Secret 错、code 过期（需 10 分钟内用）、应用未启用网盘权限。" -ForegroundColor Red
    exit 1
}
