@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Trainer environment not found. Run TRAINER_SETUP.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -u training\windows\unattended_trainer.py
set "TRAIN_EXIT=%ERRORLEVEL%"
echo.
if "%TRAIN_EXIT%"=="3" (
  echo No training was started because the approved dataset is not installed yet.
) else if not "%TRAIN_EXIT%"=="0" (
  echo Trainer exited with code %TRAIN_EXIT%. Check the run log if one was created.
)
pause
exit /b %TRAIN_EXIT%
