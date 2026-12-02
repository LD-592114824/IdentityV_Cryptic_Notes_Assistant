@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHON_EXE="
if exist ".venv-cnn\Scripts\python.exe" set "PYTHON_EXE=.venv-cnn\Scripts\python.exe"
if not defined PYTHON_EXE if exist "D:\IVH\.venv\Scripts\python.exe" set "PYTHON_EXE=D:\IVH\.venv\Scripts\python.exe"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
"%PYTHON_EXE%" "tools\nightmare_floor_binding_editor.py"
if errorlevel 1 pause
