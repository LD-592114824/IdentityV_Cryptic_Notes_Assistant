Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectDir = "D:\Codex\2026-06-23\python-opencv-16-1-16-16\game_map_identifier"
$PythonExe = Join-Path $ProjectDir ".venv-cnn\Scripts\python.exe"
$Entry = Join-Path $ProjectDir "run_app.py"

Set-Location -LiteralPath $ProjectDir
& $PythonExe $Entry

Write-Host ""
Write-Host "Program exited. Press Enter to close this window..."
[void][System.Console]::ReadLine()
