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
rem Default: 127.0.0.1 only. Pack data: user_data. Source: pasta_weight_app_v2/data.
set "LAN_FLAG="
if /i "%~1"=="--lan" (
 set "LAN_FLAG=--lan"
 shift
)
if not "%~1"=="" exit /b 1
if not exist ".venv\Scripts\python.exe" (
 echo Run setup_windows.bat first. See README_JA.md.
 pause
 exit /b 1
)
for %%F in ("%SUPPORT_DIR%\verify_install.py" "%SUPPORT_DIR%\launch_windows.py") do if not exist "%%~F" (
 echo Missing %%~F. Extract the entire ZIP and try again.
 pause
 exit /b 1
)
".venv\Scripts\python.exe" "%SUPPORT_DIR%\verify_install.py" %SOURCE_FLAG% %LAN_FLAG%
if errorlevel 1 (
 pause
 exit /b 1
)
if defined LAN_FLAG (
 choice /c YN /n /m "[Y/N] "
 if errorlevel 2 exit /b 0
 if not errorlevel 1 exit /b 0
)
".venv\Scripts\python.exe" "%SUPPORT_DIR%\launch_windows.py" %SOURCE_FLAG% %LAN_FLAG%
if errorlevel 1 (
 pause
 exit /b 1
)
exit /b 0
