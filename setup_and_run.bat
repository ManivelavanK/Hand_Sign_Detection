@echo off
echo ========================================
echo Hand Sign Detection - Complete Setup
echo ========================================
echo.

cd /d "%~dp0"

echo [1/4] Activating virtual environment...
call sign_env\Scripts\activate.bat

echo.
echo [2/4] Uninstalling conflicting packages...
pip uninstall -y tensorflow tensorflow-intel keras numpy mediapipe opencv-python cvzone

echo.
echo [3/4] Installing compatible versions...
pip install numpy==1.23.5
pip install tensorflow==2.12.0
pip install mediapipe==0.10.9
pip install opencv-python==4.8.1.78
pip install cvzone==1.5.6
pip install flask==2.3.3
pip install h5py==3.8.0

echo.
echo [4/4] Starting application...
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
