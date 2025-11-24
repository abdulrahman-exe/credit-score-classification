@echo off
echo Creating virtual environment...
python -m venv venv
if exist venv (
    echo Virtual environment created.
    echo Installing requirements...
    .\venv\Scripts\pip install -r requirements.txt
    echo Running tests...
    .\venv\Scripts\pytest
) else (
    echo Failed to create virtual environment.
)
pause
