@echo off
rem EvacSafe Train - pruvodce pipeline. Dvojklik otevre menu;
rem s argumenty spusti jeden krok, napr.:  EvacSafe.bat analyse v3,v4
rem Nova standardni kampan (bez zamereni, nic se rucne neupravuje):
rem   EvacSafe.bat new                       dalsi vN, 400 scenaru, novy seed
rem   EvacSafe.bat new --scenarios 600 --run  i simulace a kontrola
rem
rem Python se hleda v tomto poradi (pouzije se prvni, ktery nacte numpy a pandas):
rem   1. promenna EVACSAFE_PYTHON (plna cesta k python.exe), pokud je nastavena
rem   2. aktivni conda prostredi (spusteno z Anaconda Prompt)
rem   3. conda prostredi evacsafe-train: %USERPROFILE%\.conda\envs (sem conda uklada
rem      prostredi, kdyz je Anaconda/Miniconda instalovana "pro vsechny uzivatele"
rem      do C:\ProgramData) a envs v beznych instalacich Anacondy/Minicondy
rem   4. zakladni (base) Anaconda/Miniconda: profil uzivatele, LocalAppData,
rem      ProgramData (instalace "pro vsechny uzivatele"), C:\anaconda3 ...
rem   5. Python launcher "py -3"
rem   6. python v PATH (bez zastupce z Microsoft Store ve WindowsApps)
setlocal EnableExtensions
cd /d "%~dp0"

set "PY="
set "PY_PATH="
rem Zaznam o vyzkousenych interpretech; vypise se, kdyz se zadny nenajde.
set "PYLOG=%TEMP%\evacsafe_python_search.txt"
if exist "%PYLOG%" del "%PYLOG%" >nul 2>nul

if defined EVACSAFE_PYTHON call :try "%EVACSAFE_PYTHON%"
if not defined PY if defined CONDA_PREFIX call :try "%CONDA_PREFIX%\python.exe"

for %%R in (
    "%USERPROFILE%\.conda"
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\miniconda3"
    "%LOCALAPPDATA%\anaconda3"
    "%LOCALAPPDATA%\miniconda3"
    "%ProgramData%\anaconda3"
    "%ProgramData%\miniconda3"
    "%ProgramData%\Anaconda3"
    "C:\anaconda3"
    "C:\Anaconda3"
    "C:\miniconda3"
    "C:\Miniconda3"
) do (
    if not defined PY call :try "%%~R\envs\evacsafe-train\python.exe"
)
for %%R in (
    "%USERPROFILE%\anaconda3"
    "%USERPROFILE%\miniconda3"
    "%LOCALAPPDATA%\anaconda3"
    "%LOCALAPPDATA%\miniconda3"
    "%ProgramData%\anaconda3"
    "%ProgramData%\miniconda3"
    "%ProgramData%\Anaconda3"
    "C:\anaconda3"
    "C:\Anaconda3"
    "C:\miniconda3"
    "C:\Miniconda3"
) do (
    if not defined PY call :try "%%~R\python.exe"
)

if not defined PY call :try_launcher
if not defined PY call :try_path

if not defined PY (
    echo.
    echo Python s balicky numpy a pandas nenalezen.
    echo.
    if exist "%PYLOG%" (
        echo Vyzkousene interprety a jejich chyby:
        type "%PYLOG%"
    ) else (
        echo Na zadne z hledanych cest nebyl python.exe.
    )
    echo.
    echo  - Spustte EvacSafe.bat z Anaconda Prompt, nebo
    echo  - nastavte cestu k python.exe prostredi evacsafe-train rucne, napr.:
    echo      setx EVACSAFE_PYTHON "%USERPROFILE%\.conda\envs\evacsafe-train\python.exe"
    echo    a otevrete nove okno.
    echo  Slozku prostredi zjistite v Anaconda Prompt prikazem:  conda env list
    pause
    exit /b 1
)

echo Python: %PY%
rem Stejne PATH jako po "conda activate": knihovny DLL prostredi (numpy, pyarrow ...).
set "PATH=%PY_PATH%;%PATH%"
"%PY%" "01_code\pipeline.py" %*
set "CODE=%ERRORLEVEL%"
if "%~1"=="" pause
exit /b %CODE%


rem ---------------------------------------------------------------------------
rem :try "cesta\python.exe" - pouzije interpret, pokud existuje a nacte numpy a pandas.
rem Test bezi s PATH jako po "conda activate" (slozky prostredi s DLL na zacatku),
rem jinak conda Python bez aktivace nenajde knihovny numpy/pandas/pyarrow.
:try
if not exist "%~1" exit /b 0
set "CAND=%~dp1"
set "CAND=%CAND:~0,-1%"
set "CAND_PATH=%CAND%;%CAND%\Library\mingw-w64\bin;%CAND%\Library\usr\bin;%CAND%\Library\bin;%CAND%\Scripts;%CAND%\bin"
set "OLD_PATH=%PATH%"
set "PATH=%CAND_PATH%;%PATH%"
"%~1" -c "import numpy, pandas" >"%TEMP%\evacsafe_python_try.txt" 2>&1
set "RC=%ERRORLEVEL%"
set "PATH=%OLD_PATH%"
if "%RC%"=="0" (
    set "PY=%~1"
    set "PY_PATH=%CAND_PATH%"
    exit /b 0
)
>>"%PYLOG%" echo --- %~1
>>"%PYLOG%" type "%TEMP%\evacsafe_python_try.txt"
exit /b 0

rem :try_launcher - Python launcher z python.org (py.exe); zjisti cestu k python.exe.
:try_launcher
where py >nul 2>nul
if errorlevel 1 exit /b 0
for /f "usebackq delims=" %%P in (`py -3 -c "import sys; print(sys.executable)" 2^>nul`) do (
    if not defined PY call :try "%%P"
)
exit /b 0

rem :try_path - python v PATH; zastupce z Microsoft Store (WindowsApps) se preskoci,
rem protoze po spusteni jen vypise "Python was not found".
:try_path
for /f "delims=" %%P in ('where python 2^>nul ^| findstr /v /i "WindowsApps"') do (
    if not defined PY call :try "%%P"
)
exit /b 0
