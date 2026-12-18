@echo off
rem Launches the Qwen Chat server. Extra arguments are passed to "poly-chat serve".
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo Virtual environment not found at .venv. See README.md for setup.
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"
poly-chat serve --port 8000 %*
pause
