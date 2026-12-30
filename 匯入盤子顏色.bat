@echo off
chcp 65001 >nul
cd /d "%~dp0device"
set PYTHONUTF8=1
python import_colors.py %1
pause
