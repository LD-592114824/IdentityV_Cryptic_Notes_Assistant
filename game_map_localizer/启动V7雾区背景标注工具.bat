@echo off
cd /d "%~dp0"
if exist "D:\IVH\.venv\Scripts\pythonw.exe" (
  "D:\IVH\.venv\Scripts\pythonw.exe" annotation_tool\main.py --samples-root "D:\IVH\fog_background_annotation_precropped_crop_only"
) else (
  python annotation_tool\main.py --samples-root "D:\IVH\fog_background_annotation_precropped_crop_only"
)
