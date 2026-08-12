Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path (Split-Path -Parent $ProjectDir) ".venv\Scripts\python.exe"
$Entry = Join-Path $ProjectDir "run_app.py"

Set-Location -LiteralPath $ProjectDir
& $PythonExe $Entry

Write-Host ""
Write-Host "Program exited. Press Enter to close this window..."
[void][System.Console]::ReadLine()
