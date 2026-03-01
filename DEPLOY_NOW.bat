@echo off
color 0A
title Sign Language Detection - Production Deploy

echo.
echo ========================================
echo   SIGN LANGUAGE DETECTION
echo   Production Deployment
echo ========================================
echo.

cd /d "%~dp0"

REM Check if virtual environment exists
if not exist "sign_env\Scripts\activate.bat" (
    echo ERROR: Virtual environment not found!
    echo Please run: python -m venv sign_env
    pause
    exit /b 1
)

echo [1/5] Activating virtual environment...
call sign_env\Scripts\activate.bat

echo.
echo [2/5] Checking dependencies...
pip install --quiet -r requirements_production.txt

echo.
echo [3/5] Verifying model file...
if not exist "sign_language_model.h5" (
    echo.
    echo WARNING: Model file not found!
    echo Please train the model first: python train_model.py
    echo.
    pause
    exit /b 1
)

echo.
echo [4/5] Verifying Data folder...
if not exist "Data\" (
    echo.
    echo WARNING: Data folder not found!
    echo Please create Data folder with gesture images
    echo.
    pause
    exit /b 1
)

echo.
echo [5/5] Starting production server...
echo.
echo ========================================
echo   SERVER STARTING
echo ========================================
echo.
echo Local URL: http://localhost:5000
echo.
echo TO GET PUBLIC LINK:
echo 1. Download ngrok: https://ngrok.com/download
echo 2. Open NEW terminal
echo 3. Run: ngrok http 5000
echo 4. Copy the https://xxx.ngrok-free.app URL
echo.
echo ========================================
echo.

python app.py

if errorlevel 1 (
    echo.
    echo ========================================
    echo   ERROR OCCURRED
    echo ========================================
    echo.
    echo Please check:
    echo - Model file exists
    echo - Data folder exists
    echo - All dependencies installed
    echo - No other app using port 5000
    echo.
    pause
)
