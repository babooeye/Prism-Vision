@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Trainer environment not found. Run TRAINER_SETUP.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m training.windows.launch_trainer
if errorlevel 1 pause
