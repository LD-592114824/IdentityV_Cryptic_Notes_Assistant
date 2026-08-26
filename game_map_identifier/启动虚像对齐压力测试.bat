@echo off
cd /d "%~dp0"
if exist "D:\IVH\.venv\Scripts\python.exe" (
  "D:\IVH\.venv\Scripts\python.exe" "tools\run_route_overlay_stress_test.py"
) else (
  python "tools\run_route_overlay_stress_test.py"
)
