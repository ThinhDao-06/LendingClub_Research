@echo off
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
echo [1/2] Kiem thu...
pytest -q
if errorlevel 1 pause & exit /b 1
echo [2/2] Pipeline (huan luyen + phan tich nang cao)...
python -m src.run_pipeline
if errorlevel 1 pause & exit /b 1
echo.
echo HOAN TAT. Mo ung dung bang run_app_windows.bat
pause
