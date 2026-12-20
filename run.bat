@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv (
    echo Dang tao moi truong ao .venv ...
    python -m venv .venv || goto :error
    .venv\Scripts\python -m pip install --upgrade pip
    .venv\Scripts\python -m pip install -r requirements.txt || goto :error
)
.venv\Scripts\python app.py
goto :eof

:error
echo.
echo Loi: hay cai Python 3.9+ tu https://www.python.org/downloads/ (tick "Add python.exe to PATH")
pause
