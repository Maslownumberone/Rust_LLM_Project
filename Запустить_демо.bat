@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Не найдено виртуальное окружение .venv.
    echo Сначала выполните шаги установки из README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" demo_app.py
if errorlevel 1 pause
