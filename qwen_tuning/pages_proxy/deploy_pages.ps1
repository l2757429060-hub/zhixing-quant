<#
.SYNOPSIS
    Deploy qwen_tuning/pages_proxy/_worker.js to the Cloudflare Pages project "qwen-dashboard".

.DESCRIPTION
    The Pages project is the public entry point of the Qwen self-training dashboard:
        https://qwen-dashboard-6dm.pages.dev  ->  https://qwen.loadingvpn.cc.cd  ->  127.0.0.1:8090
    The proxy layer exists because the local ISP resets TLS handshakes for
    loadingvpn.cc.cd (SNI based), while *.pages.dev works fine.

    Requires an API token with "Account > Cloudflare Pages > Edit".
    The token is read from the environment only, never stored in the repo:

        $env:CF_API_TOKEN = 'cfut_xxx'
        .\qwen_tuning\pages_proxy\deploy_pages.ps1
#>
[CmdletBinding()]
param(
    [string]$Project = 'qwen-dashboard',
    [string]$AccountId = '753a3f84f2d94cef4ca1dcfc029bd5ac',
    [string]$ApiToken = $env:CF_API_TOKEN,
    [string]$WorkerFile = (Join-Path $PSScriptRoot '_worker.js')
)

$ErrorActionPreference = 'Stop'

if (-not $ApiToken) {
    throw 'Missing API token. Set $env:CF_API_TOKEN first (needs Account > Cloudflare Pages > Edit).'
}
if (-not (Test-Path -LiteralPath $WorkerFile)) {
    throw "Worker file not found: $WorkerFile"
}

$api = "https://api.cloudflare.com/client/v4/accounts/$AccountId/pages/projects/$Project"
$auth = @{ Authorization = "Bearer $ApiToken" }

# 1. Create the project when it does not exist yet (direct upload, no Git repo).
try {
    $null = Invoke-RestMethod -Uri $api -Headers $auth -Method Get -TimeoutSec 20
    Write-Host "Project exists: $Project"
}
catch {
    $body = @{ name = $Project; production_branch = 'main' } | ConvertTo-Json
    $created = Invoke-RestMethod -Uri $api -Headers $auth -Method Post -ContentType 'application/json' -Body $body -TimeoutSec 30
    Write-Host "Project created: $($created.result.name) -> $($created.result.subdomain)"
}

# 2. Upload a deployment. The manifest maps file path to sha256 of the content.
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $WorkerFile).Hash.ToLower()
$manifest = @{ '_worker.js' = $hash } | ConvertTo-Json -Compress

$raw = & curl.exe -sS --max-time 120 -X POST "$api/deployments" `
    -H "Authorization: Bearer $ApiToken" `
    -F 'branch=main' `
    -F 'commit_message=update reverse proxy worker' `
    -F "manifest=$manifest" `
    -F "_worker.js=@$WorkerFile"

$dep = $raw | ConvertFrom-Json
if (-not $dep.success) {
    throw "Deployment rejected: $($dep.errors | ConvertTo-Json -Depth 5 -Compress)"
}

$depId = $dep.result.id
Write-Host "Deployment submitted: $depId ($($dep.result.url))"

# 3. Poll until the deployment finishes.
for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Seconds 5
    $d = Invoke-RestMethod -Uri "$api/deployments/$depId" -Headers $auth -TimeoutSec 20
    $stage = $d.result.latest_stage
    Write-Host "  $($stage.name): $($stage.status)"
    if ($stage.name -eq 'deploy' -and $stage.status -eq 'success') {
        Write-Host "Done: https://$Project-6dm.pages.dev"
        return
    }
    if ($stage.status -eq 'failure') {
        throw 'Deployment failed, check the build log in the Cloudflare dashboard.'
    }
}
throw 'Deployment timed out, check the Cloudflare dashboard.'
