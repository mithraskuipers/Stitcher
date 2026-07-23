@echo off
setlocal
REM ============================================================
REM  Screenshot Stitcher launcher
REM  - Zero-dependency tool: only needs Python 3.9+ with its
REM    standard library (tkinter included). No venv, no pip
REM    install, nothing downloaded - it just runs the script.
REM ============================================================

cd /d "%~dp0"

if not exist "stitch_screenshots.py" (
    echo ERROR: stitch_screenshots.py not found in this folder:
    echo   %cd%
    pause
    exit /b 1
)
if not exist "stitch_engine.py" (
    echo ERROR: stitch_engine.py not found in this folder:
    echo   %cd%
    pause
    exit /b 1
)
if not exist "imaging.py" (
    echo ERROR: imaging.py not found in this folder:
    echo   %cd%
    pause
    exit /b 1
)

REM --- Find a usable Python interpreter ---------------------------------
set "PY_CMD="
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -c "" >nul 2>nul
    if %errorlevel%==0 set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>nul
    if %errorlevel%==0 set "PY_CMD=python"
)
if not defined PY_CMD (
    echo ERROR: Python was not found on this system.
    echo Please install Python 3.9+ from https://www.python.org/downloads/
    echo and make sure "Add python.exe to PATH" is checked during setup.
    pause
    exit /b 1
)

REM --- Run the tool -------------------------------------------------------
%PY_CMD% stitch_screenshots.py

if errorlevel 1 (
    echo.
    echo The script exited with an error ^(see above^).
    pause
)

endlocal
