param(
    [Parameter(Mandatory=$true)][string]$Version,
    [Parameter(Mandatory=$true)][string]$Announcement,
    [string]$Repository='LD-592114824/identityv-map-assistant',
    [string]$CustomDomain='feixialedi.com',
    [string]$ProxyUrl,
    [string]$Python='D:/IVH/.venv/Scripts/python.exe',
    [string]$InnoSetup='D:/IVH/software_release_20261001/InnoSetup/ISCC.exe',
    [string]$SigningKey='D:/IVH/发布密钥/第五人格摸金助手_Ed25519.pem',
    [string]$GitHubCli='D:/IVH/software_release_20261004_online/tools/gh/bin/gh.exe',
    [string]$Git='C:/Users/LD/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/git/cmd/git.exe'
)
$ErrorActionPreference='Stop'
$projectRoot=Split-Path -Parent $PSScriptRoot
if ($Version -notmatch '^\d+\.\d+\.\d+$') {throw '版本号格式应为 1.0.12'}
if ($Repository -notmatch '^([A-Za-z0-9-]+)/([A-Za-z0-9_.-]+)$') {throw '仓库格式应为 owner/repository'}
$publisher=$Matches[1].ToLowerInvariant()
$repoName=$Matches[2]
$feedUrl="https://$CustomDomain/updates/stable.json"
$releaseDir="D:/IVH/软件发布/第五人格摸金助手_${Version}_联网发布"
if (Test-Path -LiteralPath $releaseDir) {throw "发布目录已存在，请勿覆盖：$releaseDir"}
$announcementPath=(Resolve-Path -LiteralPath $Announcement).Path
if ($ProxyUrl) { $env:HTTPS_PROXY=$ProxyUrl; $env:HTTP_PROXY=$ProxyUrl }
& $GitHubCli api user --jq .login
if ($LASTEXITCODE) {throw '请先用 gh auth login 登录发布账号'}
Push-Location $projectRoot
try {
    & $Python tools/build_installer.py --output $releaseDir --iscc $InnoSetup --signing-key $SigningKey --version $Version --feed-url $feedUrl --allowed-host "www.$CustomDomain" --allowed-host "$publisher.github.io" --allowed-host github.com --allowed-host release-assets.githubusercontent.com --allowed-host objects.githubusercontent.com
    if ($LASTEXITCODE) {throw '安装包构建失败，尚未发布'}
    $installer=Join-Path $releaseDir "IdentityVTreasureAssistant-$Version-Setup.exe"
    $feed=Join-Path $releaseDir 'stable.json'
    $downloadUrl="https://github.com/$Repository/releases/download/v$Version/IdentityVTreasureAssistant-$Version-Setup.exe"
    & $Python tools/sign_release.py --key $SigningKey --installer $installer --version $Version --url $downloadUrl --announcement $announcementPath --output $feed
    if ($LASTEXITCODE) {throw '公告签名失败，尚未发布'}
    & $Python tools/publish_github_release.py --gh $GitHubCli --git $Git --installer $installer --feed $feed --update-config (Join-Path $releaseDir 'application/update_config.json') --site-dir 'D:/IVH/software_release_20261004_online/public_site' --repository $Repository --custom-domain $CustomDomain
    if ($LASTEXITCODE) {throw '发布未全部完成，请查看输出并从失败步骤恢复'}
} finally { Pop-Location }
