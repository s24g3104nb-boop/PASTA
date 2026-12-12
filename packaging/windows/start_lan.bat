@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || exit /b 1
if not exist "start_windows.bat" (
 echo Missing start_windows.bat. Extract the entire ZIP and try again.
 pause
 exit /b 1
)
call "start_windows.bat" --lan
exit /b %errorlevel%
