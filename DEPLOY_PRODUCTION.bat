@echo off
color 0A
title Deploy to Production - Get Public Link

echo.
echo ========================================
echo   PRODUCTION DEPLOYMENT HELPER
echo ========================================
echo.

cd /d "%~dp0"

echo This will help you deploy your project and get a permanent public link!
echo.
echo ========================================
echo   STEP 1: Test Locally First
echo ========================================
echo.

choice /C YN /M "Do you want to test locally first"

if errorlevel 2 goto github
if errorlevel 1 goto test

:test
echo.
echo Starting local test server...
echo Open: http://localhost:5000
echo.
python app_web.py
goto end

:github
echo.
echo ========================================
echo   STEP 2: Push to GitHub
echo ========================================
echo.
echo 1. Go to: https://github.com/new
echo 2. Create repository: sign-language-detection
echo 3. Run these commands:
echo.
echo    git init
echo    git add .
echo    git commit -m "Production deployment"
echo    git remote add origin https://github.com/YOUR_USERNAME/sign-language-detection.git
echo    git push -u origin main
echo.
echo ========================================
echo   STEP 3: Deploy to Render.com
echo ========================================
echo.
echo 1. Go to: https://render.com
echo 2. Sign up with GitHub
echo 3. Click "New +" -^> "Web Service"
echo 4. Connect your repository
echo 5. Configure:
echo    - Build: pip install -r requirements_render.txt
echo    - Start: gunicorn app_web:app
echo 6. Click "Create Web Service"
echo.
echo ========================================
echo   YOUR PUBLIC LINK:
echo ========================================
echo.
echo After deployment, you'll get:
echo https://sign-language-detection.onrender.com
echo.
echo This link:
echo  - Works forever (permanent)
echo  - Accessible from anywhere
echo  - Supports webcam
echo  - Completely FREE!
echo.
echo ========================================
echo.

:end
pause
