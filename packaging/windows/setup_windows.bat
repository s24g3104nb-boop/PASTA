@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
rem Keep cmd input ASCII. Python uses the Windows Unicode console and UTF-8 for pipes.
set "PYTHONUTF8=1"
set "SUPPORT_DIR=."
set "SOURCE_FLAG="
if /i "%~1"=="--source" (
 cd /d "..\.." || exit /b 1
 set "SUPPORT_DIR=packaging\windows"
 set "SOURCE_FLAG=--source"
 shift
)
if not "%~1"=="" exit /b 1
for %%F in ("%SUPPORT_DIR%\requirements.txt" "%SUPPORT_DIR%\verify_install.py" "%SUPPORT_DIR%\launch_windows.py" "pasta_weight_app_v2\app.py") do if not exist "%%~F" (
 echo Missing %%~F. Extract the entire ZIP and try again.
 pause
 exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
 py -3.12 -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
 if errorlevel 1 (
  python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" >nul 2>&1
  if errorlevel 1 (
   echo Install Python 3.12, then run setup_windows.bat again. See README_JA.md.
   pause
   exit /b 1
  )
  python -m venv ".venv"
 ) else (
  py -3.12 -m venv ".venv"
 )
 if errorlevel 1 (
  echo Could not create .venv. Check write access and free disk space.
  pause
  exit /b 1
 )
)
".venv\Scripts\python.exe" -c "import sys; sys.exit(sys.version_info[:2] != (3,12))"
if errorlevel 1 (
 echo Python 3.12 is required. Run setup_windows.bat in a new folder. See README_JA.md.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r "%SUPPORT_DIR%\requirements.txt"
if errorlevel 1 (
 echo Setup failed. Check your internet connection and free disk space. See README_JA.md.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" "%SUPPORT_DIR%\verify_install.py" %SOURCE_FLAG% --setup
if errorlevel 1 (
 pause
 exit /b 1
)
pause
exit /b 0
