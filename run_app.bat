@echo off
echo ========================================
echo Starting Hand Sign Detection Project
echo ========================================
echo.

cd /d "%~dp0"

echo Activating virtual environment...
call sign_env\Scripts\activate.bat

echo.
echo Installing/Checking dependencies...
pip install --quiet flask opencv-python cvzone mediapipe tensorflow numpy h5py

echo.
echo ========================================
echo Starting Flask Application...
echo ========================================
echo.
echo Open your browser and go to:
echo http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo ========================================
echo.

python app.py

pause
