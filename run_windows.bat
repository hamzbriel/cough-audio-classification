@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1
) else (
    python -c "import streamlit" >nul 2>&1
    if errorlevel 1 (
        echo Python atau Streamlit belum tersedia. Jalankan setup_windows.bat terlebih dahulu.
        pause
        exit /b 1
    )
    python -m streamlit run app.py --server.address 127.0.0.1
)
if errorlevel 1 (
    pause
    exit /b 1
)
