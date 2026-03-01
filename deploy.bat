@echo off
echo ========================================
echo Sign Language Detection - Deploy
echo ========================================
echo.
echo This will start your application and create a public link
echo.

cd /d "%~dp0"

echo [1/3] Activating environment...
call sign_env\Scripts\activate.bat

echo.
echo [2/3] Starting application...
start "Sign Language App" python app_production.py

echo.
echo Waiting for app to start...
timeout /t 5 /nobreak > nul

echo.
echo [3/3] Instructions to get public link:
echo.
echo ========================================
echo TO GET PUBLIC LINK:
echo ========================================
echo.
echo 1. Download ngrok from: https://ngrok.com/download
echo 2. Extract ngrok.exe
echo 3. Open NEW Command Prompt
echo 4. Run: ngrok http 5000
echo 5. Copy the https://xxx.ngrok-free.app URL
echo 6. Share that URL with anyone!
echo.
echo ========================================
echo Your app is running at: http://localhost:5000
echo ========================================
echo.
echo Press any key to stop the server...
pause > nul

taskkill /F /FI "WINDOWTITLE eq Sign Language App*"
