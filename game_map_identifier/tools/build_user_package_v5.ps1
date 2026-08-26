param(
    [string]$OutputRoot = "C:\Users\LD\Desktop\摸金工具",
    [string]$PackageName = "IdentityV_Cryptic_Notes_Assistant_V5.1",
    [string]$PackageVersion = "V5.1",
    [string]$SourceRevision = "V5.1; nightmare clean, Zhanshi, Lianghapi route versions, piecewise route transforms, and unified player markers"
)

$ErrorActionPreference = "Stop"

$identifierRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $identifierRoot
$localizerRoot = Join-Path $workspaceRoot "game_map_localizer"
$sharedAssets = "D:\IVH\assets"
$referencePackage = Join-Path $OutputRoot "IdentityV_Cryptic_Notes_Assistant_V4.6"
$destination = Join-Path $OutputRoot $PackageName
$nightmareRoot = Join-Path $OutputRoot "nightmare_maps"
$nightmareZhanshiSource = Join-Path $identifierRoot "assets\nightmare_route_maps_zhanshi_full_coffin_rebuilt"
if (-not (Test-Path -LiteralPath $nightmareZhanshiSource -PathType Container)) {
    $nightmareZhanshiSource = Join-Path $nightmareRoot "route\zhanshi"
}
$nightmareLianghapiSource = Join-Path $identifierRoot "assets\nightmare_route_maps_lianghapi_rebuilt"
if (-not (Test-Path -LiteralPath $nightmareLianghapiSource -PathType Container)) {
    $nightmareLianghapiSource = Join-Path $nightmareRoot "route\lianghapi"
}
$nightmareZhanshiFastSource = Join-Path $identifierRoot "assets\nightmare_route_maps_zhanshi_rebuilt"
if (-not (Test-Path -LiteralPath $nightmareZhanshiFastSource -PathType Container)) {
    $nightmareZhanshiFastSource = $nightmareZhanshiSource
}
$nightmareEntrySource = Join-Path $identifierRoot "assets\entry_templates\nightmare"
$nightmareEntryLockPath = Join-Path $identifierRoot "config\nightmare_entry_examples.lock.json"

if (Test-Path -LiteralPath $destination) {
    throw "目标用户包已存在，拒绝覆盖：$destination"
}
foreach ($required in @(
    (Join-Path $referencePackage "assets\icons"),
    (Join-Path $identifierRoot "dist\GameMapIdentifier\GameMapIdentifier.exe"),
    (Join-Path $localizerRoot "dist\GameMapLocalizer\GameMapLocalizer.exe"),
    (Join-Path $nightmareRoot "clean_template"),
    $nightmareZhanshiSource,
    $nightmareZhanshiFastSource,
    $nightmareLianghapiSource
)) {
    if (-not (Test-Path -LiteralPath $required)) {
        throw "缺少组包源：$required"
    }
}

function Ensure-Directory([string]$Path) {
    New-Item -ItemType Directory -Path $Path -Force | Out-Null
}

function Copy-DirectoryContents([string]$Source, [string]$Destination) {
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        throw "缺少目录：$Source"
    }
    Ensure-Directory $Destination
    Get-ChildItem -LiteralPath $Source -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $Destination -Recurse -Force
    }
}

function Assert-NightmareEntryExamplesLocked {
    if (-not (Test-Path -LiteralPath $nightmareEntryLockPath -PathType Leaf)) {
        throw "缺少噩梦入口例图锁定清单：$nightmareEntryLockPath"
    }
    $lock = Get-Content -Raw -LiteralPath $nightmareEntryLockPath -Encoding utf8 | ConvertFrom-Json
    if ([string]$lock.profile -ne "nightmare" -or @($lock.entries).Count -ne 13) {
        throw "噩梦入口例图锁定清单必须完整包含 13 个布局"
    }
    foreach ($entry in $lock.entries) {
        $path = Join-Path $nightmareEntrySource ([string]$entry.target)
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "缺少锁定的噩梦入口例图：$path"
        }
        if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne [string]$entry.sha256) {
            throw "噩梦入口例图哈希不匹配：$($entry.target)"
        }
    }
}

Assert-NightmareEntryExamplesLocked
Ensure-Directory $destination

# Main executable and runtime.
$identifierDist = Join-Path $identifierRoot "dist\GameMapIdentifier"
Copy-Item -LiteralPath (Join-Path $identifierDist "GameMapIdentifier.exe") -Destination $destination
Copy-DirectoryContents (Join-Path $identifierDist "_internal") (Join-Path $destination "_internal")

# User-facing assets kept from V4.6 plus the current visual assets and routes.
Ensure-Directory (Join-Path $destination "assets")
Copy-DirectoryContents (Join-Path $identifierRoot "assets\ui") (Join-Path $destination "assets\ui")
Copy-DirectoryContents (Join-Path $referencePackage "assets\icons") (Join-Path $destination "assets\icons")
Copy-DirectoryContents (Join-Path $identifierRoot "assets\route_maps_zhanshi") (Join-Path $destination "assets\route_maps_zhanshi")
Copy-DirectoryContents $nightmareZhanshiSource (Join-Path $destination "assets\nightmare_route_maps_zhanshi")
Copy-DirectoryContents $nightmareLianghapiSource (Join-Path $destination "assets\nightmare_route_maps_lianghapi")
Copy-DirectoryContents $nightmareZhanshiSource (Join-Path $destination "assets\nightmare_route_maps_zhanshi_full_coffin")
Copy-DirectoryContents $nightmareZhanshiFastSource (Join-Path $destination "assets\nightmare_route_maps_zhanshi_fast")
Copy-DirectoryContents (Join-Path $identifierRoot "assets\route_maps_zhanshi_fast") (Join-Path $destination "assets\route_maps_zhanshi_fast")
Ensure-Directory (Join-Path $destination "assets\debug")
Copy-Item -LiteralPath (Join-Path $referencePackage "玩家使用说明.docx") -Destination $destination
Copy-Item -LiteralPath (Join-Path $referencePackage "诊断日志说明.txt") -Destination $destination

# Difficulty assets follow the established V4.6 layout.
Copy-DirectoryContents (Join-Path $sharedAssets "route_maps") (Join-Path $destination "data\maps")
Copy-DirectoryContents (Join-Path $sharedAssets "entry_templates") (Join-Path $destination "data\entry")
Copy-DirectoryContents $nightmareEntrySource (Join-Path $destination "data\entry\nightmare")
Copy-DirectoryContents (Join-Path $sharedAssets "clean_templates\first_floor") (Join-Path $destination "data\templates\first_floor")
Copy-DirectoryContents (Join-Path $sharedAssets "clean_templates\second_floor") (Join-Path $destination "data\templates\second_floor")

# Nightmare clean templates are used directly by the GUI; preserve their layout ids and floor filenames.
Copy-DirectoryContents (Join-Path $nightmareRoot "clean_template") (Join-Path $destination "data\nightmare_clean_templates")

# CNN models for both profiles.
Ensure-Directory (Join-Path $destination "models")
foreach ($name in @("map_cnn.onnx", "map_cnn_info.json", "nightmare_map_cnn.onnx", "nightmare_map_cnn_info.json")) {
    Copy-Item -LiteralPath (Join-Path $identifierRoot "models\$name") -Destination (Join-Path $destination "models")
}

# Copy current runtime configuration, then remove local-machine settings and absolute asset locations.
Copy-DirectoryContents (Join-Path $identifierRoot "config") (Join-Path $destination "config")
Remove-Item -LiteralPath (Join-Path $destination "config\backup") -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $destination "config\backups") -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $destination "config\nightmare_zhanshi_route_map_affines_candidates.json") -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $destination "config\nightmare_zhanshi_route_map_uniform_scale_candidates.json") -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $destination "config\nightmare_zhanshi_route_map_affines_review_candidates.json") -ErrorAction SilentlyContinue
Remove-Item -LiteralPath (Join-Path $destination "config\nightmare_lianghapi_route_map_affines_candidates.json") -ErrorAction SilentlyContinue
Get-ChildItem -LiteralPath (Join-Path $destination "config") -File -Filter "*candidate*.json" |
    Remove-Item -Force -ErrorAction Stop
$configPath = Join-Path $destination "config\config.json"
$config = Get-Content -Raw -LiteralPath $configPath | ConvertFrom-Json
$config.structure_registration_templates_dir = "data/templates/first_floor"
$config.floor_template_maps_dir = "data/templates/first_floor"
$config.second_floor_template_maps_dir = "data/templates/second_floor"
$config.second_floor_structure_templates_dir = "data/templates/second_floor"
$config.recognition_entry_template_dir = "data/entry"
$config.nightmare_recognition_entry_template_dir = "data/entry/nightmare"
$config.route_template_maps_dir = "data/maps"
$config.ambiguous_map_entry_dir = "data/entry"
$config.nightmare_clean_template_dir = "data/nightmare_clean_templates"
$config.nightmare_zhanshi_route_maps_dir = "assets/nightmare_route_maps_zhanshi"
$config.nightmare_zhanshi_fast_route_maps_dir = "assets/nightmare_route_maps_zhanshi_fast"
$config.nightmare_zhanshi_full_coffin_route_maps_dir = "assets/nightmare_route_maps_zhanshi_full_coffin"
$config.nightmare_lianghapi_route_maps_dir = "assets/nightmare_route_maps_lianghapi"
$config.difficulty_zhanshi_fast_route_maps_dir = "assets/route_maps_zhanshi_fast"
$config.semantic_cv_project_dir = "game_map_localizer"
$config.user_feature_area_configured = $false
$config.user_location_area_configured = $false
$config.semantic_cv_development_roi_capture_enabled = $false
$config.game_window_title = ""
$config.game_window_capture_mode = "auto"
$config.game_window_title_candidates = @("第五人格", "Identity V", "IdentityV")
$config.PSObject.Properties.Remove("semantic_cv_python")
$config | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $configPath -Encoding utf8

$mapsPath = Join-Path $destination "config\maps.json"
$maps = Get-Content -Raw -LiteralPath $mapsPath | ConvertFrom-Json
foreach ($property in $maps.PSObject.Properties) {
    $fileName = [System.IO.Path]::GetFileName([string]$property.Value.full_image)
    $property.Value.full_image = "data/templates/first_floor/$fileName"
}
$maps | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $mapsPath -Encoding utf8

& "D:\IVH\.venv\Scripts\python.exe" (Join-Path $identifierRoot "tools\sanitize_user_package_paths.py") $destination
if ($LASTEXITCODE -ne 0) { throw "用户包配置路径整理失败" }

# These paths are release metadata only, but keep both nightmare route versions portable for support exports.
foreach ($routeSpec in @(
    @{ File = "nightmare_zhanshi_route_map_affines.json"; AssetDir = "assets/nightmare_route_maps_zhanshi" },
    @{ File = "nightmare_zhanshi_full_coffin_route_map_affines.json"; AssetDir = "assets/nightmare_route_maps_zhanshi_full_coffin" },
    @{ File = "nightmare_lianghapi_route_map_affines.json"; AssetDir = "assets/nightmare_route_maps_lianghapi" }
)) {
    $nightmareAffinePath = Join-Path $destination ("config\" + $routeSpec.File)
    $nightmareAffines = Get-Content -Raw -LiteralPath $nightmareAffinePath | ConvertFrom-Json
    foreach ($property in $nightmareAffines.maps.PSObject.Properties) {
        $entry = $property.Value
        if ($null -ne $entry.route_image) {
            $entry.route_image = "$($routeSpec.AssetDir)/$([System.IO.Path]::GetFileName([string]$entry.route_image))"
        }
        if ($null -ne $entry.template_image) {
            $relativeTemplate = [System.IO.Path]::GetRelativePath((Join-Path $nightmareRoot "clean_template"), [string]$entry.template_image)
            $entry.template_image = "data/nightmare_clean_templates/$($relativeTemplate.Replace('\', '/'))"
        }
    }
    $nightmareAffines | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $nightmareAffinePath -Encoding utf8
}

# Frozen localizer plus all current processed and clean nightmare templates.
$localizerDist = Join-Path $localizerRoot "dist\GameMapLocalizer"
Copy-DirectoryContents $localizerDist (Join-Path $destination "game_map_localizer")
Copy-DirectoryContents (Join-Path $localizerRoot "templates_processed") (Join-Path $destination "game_map_localizer\templates_processed")
Copy-DirectoryContents (Join-Path $localizerRoot "templates_nightmare_clean") (Join-Path $destination "game_map_localizer\templates_nightmare_clean")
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
    package_version = $PackageVersion
    built_at = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss zzz")
    creator = "B站_飞侠樂迪"
    distribution = "免费提供并开放源代码，采用作者限制性授权，禁止二次贩卖"
    source_revision = $SourceRevision
}
$manifest | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $destination "版本信息.json") -Encoding utf8

Write-Output $destination
