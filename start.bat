@echo off
rem Windows shortcut for:  python run.py   (double-click this file or run it in a terminal)
cd /d "%~dp0"
where py >nul 2>nul && (py -3 run.py %*) || (python run.py %*)
if errorlevel 1 pause
