@echo off
cd /d "%~dp0"
python studio_server.py --open
if errorlevel 1 pause
