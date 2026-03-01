@echo off
color 0E
title ngrok Setup Helper

echo.
echo ========================================
echo   ngrok Setup Helper
echo ========================================
echo.

echo Your authtoken: 3AKZZemIZXEnD2E6C2EJGvAK6Pw_6YpCDam4CPmb8dob4x4B
echo.

echo STEPS:
echo.
echo 1. Where did you extract ngrok.exe?
echo    Example: C:\Users\adith\Downloads\ngrok
echo.
echo 2. Open Command Prompt in that folder:
echo    - Go to the folder in File Explorer
echo    - Type "cmd" in the address bar
echo    - Press Enter
echo.
echo 3. Run this command:
echo    ngrok authtoken 3AKZZemIZXEnD2E6C2EJGvAK6Pw_6YpCDam4CPmb8dob4x4B
echo.
echo 4. Then run:
echo    ngrok http 5000
echo.
echo ========================================
echo.
echo OR - Add ngrok to PATH (easier):
echo.
echo 1. Copy ngrok.exe to: C:\Windows\System32\
echo 2. Then you can run "ngrok" from anywhere!
echo.
echo ========================================
echo.
echo ALTERNATIVE: Use Local Network Instead
echo.
echo Just run: DEPLOY_LOCAL.bat
echo No ngrok needed!
echo.
echo ========================================
echo.

pause
