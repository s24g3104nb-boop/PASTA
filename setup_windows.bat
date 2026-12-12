@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if not exist "packaging\windows\setup_windows.bat" (
 echo Missing packaging\windows\setup_windows.bat. Extract the entire ZIP and try again.
 pause
 exit /b 1
)
call "packaging\windows\setup_windows.bat" --source
exit /b %errorlevel%
