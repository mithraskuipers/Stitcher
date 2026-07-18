@echo off
setlocal enabledelayedexpansion
REM ============================================================
REM  Screenshot Stitcher launcher
REM  - Runs with normal user rights only, never asks for admin.
REM  - Creates a local virtual environment on first run.
REM  - Installs/updates dependencies from requirements.txt.
REM  - Launches the Tkinter GUI (stitch_screenshots.py).
REM ============================================================

cd /d "%~dp0"

set "VENV_DIR=%~dp0.venv"
set "PY_EXE=%VENV_DIR%\Scripts\python.exe"

if not exist "stitch_screenshots.py" (
    echo ERROR: stitch_screenshots.py not found in this folder:
    echo   %cd%
    pause
    exit /b 1
)

REM --- Find a usable Python interpreter to build the venv with ---------
set "BASE_PY="
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -c "" >nul 2>nul
    if %errorlevel%==0 set "BASE_PY=py -3"
)
if not defined BASE_PY (
    where python >nul 2>nul
    if %errorlevel%==0 set "BASE_PY=python"
)
if not defined BASE_PY (
    echo ERROR: Python was not found on this system.
    echo Please install Python 3.9+ from https://www.python.org/downloads/
    echo and make sure "Add python.exe to PATH" is checked during setup.
    pause
    exit /b 1
)

REM --- Create the virtual environment if it doesn't exist yet ----------
if not exist "%PY_EXE%" (
    echo Creating virtual environment in ".venv" ...
    %BASE_PY% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo ERROR: Failed to create the virtual environment.
        pause
        exit /b 1
    )
)

REM --- Install / update dependencies ------------------------------------
echo Checking dependencies ...
"%PY_EXE%" -m pip install --upgrade pip --quiet --disable-pip-version-check
"%PY_EXE%" -m pip install -r requirements.txt --quiet --disable-pip-version-check
if errorlevel 1 (
    echo ERROR: Failed to install required Python packages.
    pause
    exit /b 1
)

REM --- Run the tool -------------------------------------------------------
echo Starting Screenshot Stitcher ...
"%PY_EXE%" stitch_screenshots.py

if errorlevel 1 (
    echo.
    echo The script exited with an error ^(see above^).
    pause
)

endlocal
