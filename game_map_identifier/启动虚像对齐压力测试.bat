@echo off
cd /d "%~dp0"
if exist "D:\IVH\.venv\Scripts\pythonw.exe" (
  start "" /b "D:\IVH\.venv\Scripts\pythonw.exe" "tools\run_route_overlay_stress_test.py"
) else (
  start "" /b pythonw "tools\run_route_overlay_stress_test.py"
)
exit /b
