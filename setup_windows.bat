@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
python -c "import sys; sys.exit(not ((3, 12) <= sys.version_info[:2] <= (3, 13) and sys.maxsize > 2**32))" >nul 2>&1
if errorlevel 1 goto launcher
python -m venv .venv
if errorlevel 1 goto failed
goto install
:launcher
py -3.12 -m venv .venv
if not errorlevel 1 goto install
py -3.13 -m venv .venv
if errorlevel 1 (
    echo Python 3.12 atau 3.13 64-bit belum ditemukan. Instal dari python.org.
    pause
    exit /b 1
)
:install
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Instalasi selesai. Jalankan run_windows.bat untuk membuka aplikasi.
pause
exit /b 0
:failed
echo Instalasi belum selesai. Periksa pesan kesalahan di atas.
pause
exit /b 1
