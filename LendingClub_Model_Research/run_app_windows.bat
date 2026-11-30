@echo off
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo Chua co moi truong .venv. Hay chay run_windows.bat truoc.
  pause & exit /b 1
)
call .venv\Scripts\activate.bat
python runapp.py
pause
