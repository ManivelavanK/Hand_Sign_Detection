@echo off
color 0B
title Sign Language Detection - Local Network Deploy

echo.
echo ========================================
echo   SIGN LANGUAGE DETECTION
echo   Local Network Deployment
echo ========================================
echo.

cd /d "%~dp0"

echo [1/3] Activating virtual environment...
call sign_env\Scripts\activate.bat

echo.
echo [2/3] Starting server...
echo.

REM Get local IP address
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /c:"IPv4"') do set IP=%%a
set IP=%IP:~1%

echo ========================================
echo   SERVER RUNNING
echo ========================================
echo.
echo Local Access:
echo   http://localhost:5000
echo.
echo Network Access (share this):
echo   http://%IP%:5000
echo.
echo ========================================
echo.
echo INSTRUCTIONS:
echo 1. Share the Network URL with others on same WiFi
echo 2. They can access from any device
echo 3. Keep this window open
echo.
echo Press Ctrl+C to stop the server
echo ========================================
echo.

python app.py

pause
