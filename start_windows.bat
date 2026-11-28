@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 goto folder_error
if exist ".venv\Scripts\python.exe" goto local_python
if not defined VIRTUAL_ENV goto find_py
if exist "%VIRTUAL_ENV%\Scripts\python.exe" goto active_python
:find_py
where py >nul 2>nul
if errorlevel 1 goto find_python
py -3.12 -c "import sys" >nul 2>nul
if errorlevel 1 goto find_python
py -3.12 "adsorption_support\launcher.py"
goto finished
:find_python
where python >nul 2>nul
if errorlevel 1 goto no_python
python "adsorption_support\launcher.py"
goto finished
:local_python
".venv\Scripts\python.exe" "adsorption_support\launcher.py"
goto finished
:active_python
"%VIRTUAL_ENV%\Scripts\python.exe" "adsorption_support\launcher.py"
goto finished
:no_python
echo Cannot find Python 3.12. Install Python, then restart this launcher.
set "APP_STATUS=2"
goto cleanup
:finished
set "APP_STATUS=%ERRORLEVEL%"
:cleanup
popd
if not "%APP_STATUS%"=="0" pause
exit /b %APP_STATUS%
:folder_error
echo Cannot open the application folder.
pause
exit /b 2
