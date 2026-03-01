@echo off
echo ========================================
echo Hand Sign Detection Project
echo ========================================
echo.

cd /d "%~dp0"

echo Starting application...
echo.
echo IMPORTANT: If you see errors, close ALL Python windows and run this again
echo.
echo Open your browser and go to:
echo http://localhost:5000
echo.
echo Press Ctrl+C to stop
echo ========================================
echo.

python app.py

if errorlevel 1 (
    echo.
    echo ========================================
    echo ERROR DETECTED!
    echo ========================================
    echo.
    echo Please run these commands manually:
    echo.
    echo 1. Close ALL Python/Command Prompt windows
    echo 2. Open NEW Command Prompt as Administrator
    echo 3. Run: cd "%~dp0"
    echo 4. Run: sign_env\Scripts\activate
    echo 5. Run: pip install numpy==1.23.5 tensorflow==2.12.0 mediapipe==0.10.9 opencv-python cvzone flask
    echo 6. Run: python app.py
    echo.
    pause
)
