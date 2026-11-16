@echo off
REM run_web.bat — Windows One-Click Launch Script
cd /d "%~dp0"

IF EXIST ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) ELSE IF EXIST "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
) ELSE IF EXIST "..\.venv\Scripts\activate.bat" (
    call ..\.venv\Scripts\activate.bat
) ELSE IF EXIST "C:\Users\USER\Music\Comvis\.venv\Scripts\activate.bat" (
    call "C:\Users\USER\Music\Comvis\.venv\Scripts\activate.bat"
)

python run.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [!] Terjadi kesalahan saat menjalankan aplikasi.
    pause
)
