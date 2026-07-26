@echo off
cd /d "%~dp0"
".\.venv-cnn\Scripts\python.exe" "tools\floor_transition_link_editor.py" --config "config\config.json"
