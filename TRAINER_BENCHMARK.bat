@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Trainer environment not found. Run TRAINER_SETUP.bat first.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -u training\windows\unattended_trainer.py --config training\windows\benchmark_run.json
set "TRAIN_EXIT=%ERRORLEVEL%"
echo.
if not "%TRAIN_EXIT%"=="0" echo Benchmark stopped with exit code %TRAIN_EXIT%. Read the error above.
pause
exit /b %TRAIN_EXIT%
