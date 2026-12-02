param(
    [string]$OutputRoot = "C:\Users\LD\Desktop\摸金工具",
    [string]$PackageName = "IdentityV_Cryptic_Notes_Assistant_V4.1"
)

$ErrorActionPreference = "Stop"

$identifierRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $identifierRoot
$localizerRoot = Join-Path $workspaceRoot "game_map_localizer"
$sharedAssets = "D:\IVH\assets"
$nightmareEntrySource = Join-Path $identifierRoot "assets\entry_templates\nightmare"
$nightmareEntryLockPath = Join-Path $identifierRoot "config\nightmare_entry_examples.lock.json"
$referencePackage = Join-Path $OutputRoot "IdentityV_Cryptic_Notes_Assistant_V4"
$destination = Join-Path $OutputRoot $PackageName

if (-not (Test-Path -LiteralPath (Join-Path $referencePackage "assets\icons"))) {
    $v43Reference = Join-Path $OutputRoot "IdentityV_Cryptic_Notes_Assistant_V4.3"
    if (Test-Path -LiteralPath (Join-Path $v43Reference "assets\icons")) {
        $referencePackage = $v43Reference
    }
}

if (-not (Test-Path -LiteralPath (Join-Path $referencePackage "assets\icons"))) {
    $fallbackReference = Get-ChildItem -LiteralPath $OutputRoot -Directory -Filter "IdentityV_Cryptic_Notes_Assistant_V4.1_backup_*" |
        Sort-Object LastWriteTime -Descending |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName "assets\icons") } |
        Select-Object -First 1
    if ($null -ne $fallbackReference) {
        $referencePackage = $fallbackReference.FullName
    }
}

if (Test-Path -LiteralPath $destination) {
    throw "目标用户包已存在，拒绝覆盖：$destination"
}

function Ensure-Directory([string]$Path) {
    New-Item -ItemType Directory -Path $Path -Force | Out-Null
}

function Copy-DirectoryContents([string]$Source, [string]$Destination) {
    if (-not (Test-Path -LiteralPath $Source)) {
        throw "缺少组包源目录：$Source"
    }
    Ensure-Directory $Destination
    Get-ChildItem -LiteralPath $Source -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $Destination -Recurse -Force
    }
}

function Assert-NightmareEntryExamplesLocked {
    if (-not (Test-Path -LiteralPath $nightmareEntryLockPath)) {
        throw "缺少噩梦例图锁定清单：$nightmareEntryLockPath"
    }
    $lock = Get-Content -Raw -LiteralPath $nightmareEntryLockPath -Encoding utf8 | ConvertFrom-Json
    if ([string]$lock.profile -ne "nightmare" -or @($lock.entries).Count -ne 13) {
        throw "噩梦例图锁定清单必须完整包含 13 个布局"
    }
    foreach ($entry in $lock.entries) {
        $path = Join-Path $nightmareEntrySource ([string]$entry.target)
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "缺少锁定的噩梦例图：$path"
        }
        $actualHash = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
        if ($actualHash -ne [string]$entry.sha256) {
            throw "噩梦例图已偏离锁定版本：$($entry.target)"
        }
    }
}

Assert-NightmareEntryExamplesLocked
Ensure-Directory $destination

$identifierDist = Join-Path $identifierRoot "dist\GameMapIdentifier"
Copy-Item -LiteralPath (Join-Path $identifierDist "GameMapIdentifier.exe") -Destination $destination
Copy-DirectoryContents (Join-Path $identifierDist "_internal") (Join-Path $destination "_internal")

Ensure-Directory (Join-Path $destination "assets")
Copy-DirectoryContents (Join-Path $identifierRoot "assets\ui") (Join-Path $destination "assets\ui")
Copy-DirectoryContents (Join-Path $referencePackage "assets\icons") (Join-Path $destination "assets\icons")
Copy-DirectoryContents (Join-Path $identifierRoot "assets\route_maps_zhanshi") (Join-Path $destination "assets\route_maps_zhanshi")
Ensure-Directory (Join-Path $destination "assets\debug")
Copy-Item -LiteralPath (Join-Path $referencePackage "玩家使用说明.docx") -Destination $destination

Copy-DirectoryContents (Join-Path $sharedAssets "route_maps") (Join-Path $destination "data\maps")
Copy-DirectoryContents (Join-Path $sharedAssets "entry_templates") (Join-Path $destination "data\entry")
Copy-DirectoryContents $nightmareEntrySource (Join-Path $destination "data\entry\nightmare")
Copy-DirectoryContents (Join-Path $sharedAssets "clean_templates\first_floor") (Join-Path $destination "data\templates\first_floor")
Copy-DirectoryContents (Join-Path $sharedAssets "clean_templates\second_floor") (Join-Path $destination "data\templates\second_floor")

Ensure-Directory (Join-Path $destination "models")
Copy-Item -LiteralPath (Join-Path $identifierRoot "models\map_cnn.onnx") -Destination (Join-Path $destination "models")
Copy-Item -LiteralPath (Join-Path $identifierRoot "models\map_cnn_info.json") -Destination (Join-Path $destination "models")

Ensure-Directory (Join-Path $destination "config")
Get-ChildItem -LiteralPath (Join-Path $identifierRoot "config") -File | ForEach-Object {
    Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $destination "config") -Force
}

$configPath = Join-Path $destination "config\config.json"
$config = Get-Content -Raw -LiteralPath (Join-Path $identifierRoot "config\config.json") | ConvertFrom-Json
$config.structure_registration_templates_dir = "data/templates/first_floor"
$config.floor_template_maps_dir = "data/templates/first_floor"
$config.second_floor_template_maps_dir = "data/templates/second_floor"
$config.second_floor_structure_templates_dir = "data/templates/second_floor"
$config.recognition_entry_template_dir = "data/entry"
$config.nightmare_recognition_entry_template_dir = "data/entry/nightmare"
$config.route_template_maps_dir = "data/maps"
$config.ambiguous_map_entry_dir = "data/entry"
$config.semantic_cv_project_dir = "game_map_localizer"
$config.user_feature_area_configured = $false
$config.user_location_area_configured = $false
$config.game_window_title = ""
$config.game_window_capture_mode = "auto"
$config.game_window_title_candidates = @("第五人格", "Identity V", "IdentityV")
$config.PSObject.Properties.Remove("semantic_cv_python")
$config | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $configPath -Encoding utf8

$mapsPath = Join-Path $destination "config\maps.json"
$maps = Get-Content -Raw -LiteralPath (Join-Path $identifierRoot "config\maps.json") | ConvertFrom-Json
foreach ($property in $maps.PSObject.Properties) {
    $fileName = [System.IO.Path]::GetFileName([string]$property.Value.full_image)
    $property.Value.full_image = "data/templates/first_floor/$fileName"
}
$maps | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $mapsPath -Encoding utf8

& (Join-Path $identifierRoot "..\..\.venv\Scripts\python.exe") `
    (Join-Path $identifierRoot "tools\sanitize_user_package_paths.py") $destination
if ($LASTEXITCODE -ne 0) {
    throw "用户包配置路径整理失败"
}

$localizerDist = Join-Path $localizerRoot "dist\GameMapLocalizer"
Copy-DirectoryContents $localizerDist (Join-Path $destination "game_map_localizer")
Copy-DirectoryContents (Join-Path $localizerRoot "templates_processed") (Join-Path $destination "game_map_localizer\templates_processed")
Ensure-Directory (Join-Path $destination "game_map_localizer\player_marker_yolo_runs\yolo11n_player_markers_v4\weights")
Copy-Item -LiteralPath (Join-Path $localizerRoot "player_marker_yolo_runs\yolo11n_player_markers_v4\weights\best_opset12.onnx") -Destination (Join-Path $destination "game_map_localizer\player_marker_yolo_runs\yolo11n_player_markers_v4\weights")

$localizerConfig = Get-Content -Raw -LiteralPath (Join-Path $localizerRoot "config.yaml")
$localizerConfig = $localizerConfig -replace '(?m)^template_dir:.*$', 'template_dir: ../data/templates/second_floor'
$localizerConfig = $localizerConfig -replace '(?m)^per_layout_scale_path:.*$', 'per_layout_scale_path: ../config/per_layout_semantic_cv_scales.json'
$localizerConfig | Set-Content -LiteralPath (Join-Path $destination "game_map_localizer\config.yaml") -Encoding utf8

@'
@echo off
cd /d "%~dp0"
start "" "%~dp0GameMapIdentifier.exe"
'@ | Set-Content -LiteralPath (Join-Path $destination "启动工具.bat") -Encoding ascii

@'
@echo off
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%~dp0GameMapIdentifier.exe' -Verb RunAs"
'@ | Set-Content -LiteralPath (Join-Path $destination "以管理员身份启动工具.bat") -Encoding ascii

$manifest = [ordered]@{
    package_name = $PackageName
    package_version = $PackageName -replace '^.*_(V\d+(?:\.\d+)?)$', '$1'
    built_at = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss zzz")
    creator = "B站_飞侠樂迪"
    distribution = "免费提供并开放源代码，采用作者限制性授权，禁止二次贩卖"
    source_revision = "2026-08-06 current workspace"
}
$manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $destination "版本信息.json") -Encoding utf8

Write-Output $destination




