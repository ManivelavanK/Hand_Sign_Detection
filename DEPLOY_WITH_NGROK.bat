@echo off
color 0A
title Sign Language Detection - Deploy with ngrok

echo.
echo ========================================
echo   SIGN LANGUAGE DETECTION
echo   Public Deployment with ngrok
echo ========================================
echo.

cd /d "%~dp0"

echo [1/2] Starting your application...
start "Sign Language App" cmd /k "sign_env\Scripts\activate && python app.py"

echo.
echo Waiting for app to start...
timeout /t 5 /nobreak > nul

echo.
echo [2/2] Starting ngrok tunnel...
echo.
echo ========================================
echo   GETTING YOUR PUBLIC LINK...
echo ========================================
echo.

cd C:\Users\adith\OneDrive\Desktop
ngrok http 5000

pause
