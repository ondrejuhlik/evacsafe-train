@echo off
rem EvacSafe Train - pruvodce pipeline. Dvojklik otevre menu;
rem s argumenty spusti jeden krok, napr.:  EvacSafe.bat analyse v3,v4
setlocal
cd /d "%~dp0"

set "PY=python"
where python >nul 2>nul
if errorlevel 1 (
    if exist "%USERPROFILE%\anaconda3\python.exe" (
        set "PY=%USERPROFILE%\anaconda3\python.exe"
    ) else (
        echo Python nenalezen. Spustte z Anaconda Prompt nebo pridejte python do PATH.
        pause
        exit /b 1
    )
)

"%PY%" "01_code\pipeline.py" %*
set "CODE=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %CODE%
