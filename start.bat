@echo off
echo 🚀 Starting Sign Language Detection Project...
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found! Please install Python 3.9+
    pause
    exit /b 1
)

REM Check if virtual environment exists
if not exist "sign_env" (
    echo 📦 Creating virtual environment...
    python -m venv sign_env
)

REM Activate virtual environment
echo 🔧 Activating virtual environment...
call sign_env\Scripts\activate

REM Install dependencies
echo 📥 Installing dependencies...
pip install -r requirements_web.txt

REM Check if model exists
if not exist "sign_language_model.h5" (
    echo ⚠️  Model file not found!
    echo Please train your model first:
    echo 1. python collect_data.py
    echo 2. python train_model.py
    pause
)

REM Start the application
echo 🚀 Starting application...
echo 🌐 Opening http://localhost:5000
start http://localhost:5000
python app.py

pause