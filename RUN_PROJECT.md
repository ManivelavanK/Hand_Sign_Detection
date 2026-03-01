# 🚀 How to Run Sign Language Detection Project

## Option 1: Local Full Version (Recommended)

### Prerequisites
- Python 3.9+
- Webcam
- Git

### Quick Start
```bash
# 1. Clone repository
git clone https://github.com/yourusername/sign-language-detection.git
cd sign-language-detection

# 2. Install dependencies
pip install -r requirements_web.txt

# 3. Run the application
python app.py

# 4. Open browser
# Go to: http://localhost:5000
```

### Alternative: Use Virtual Environment
```bash
# Create virtual environment
python -m venv sign_env

# Activate (Windows)
sign_env\Scripts\activate

# Activate (Mac/Linux)
source sign_env/bin/activate

# Install dependencies
pip install -r requirements_web.txt

# Run project
python app.py
```

## Option 2: Quick Launcher (Windows)
```bash
# Double-click this file:
run_web.py
```

## Option 3: Web Version (Vercel)
- Visit: https://your-app-name.vercel.app
- Camera works in browser (no AI detection)

## 🎯 Features Available

### Local Version (Full Features)
- ✅ Real-time camera access
- ✅ AI sign language detection
- ✅ 5 signs: Hello, Thank You, I Love You, Yes, No
- ✅ Confidence scoring
- ✅ Session statistics

### Web Version (Limited)
- ✅ Camera access via browser
- ✅ Frame capture
- ❌ No AI detection (privacy/serverless limits)

## 🔧 Troubleshooting

### Camera Issues
```bash
# Check camera permissions
# Ensure no other apps using camera
# Try different camera index in app.py (change 0 to 1)
```

### Missing Dependencies
```bash
pip install --upgrade pip
pip install -r requirements_web.txt
```

### Model Missing
```bash
# Train your model first:
python collect_data.py  # Collect training data
python train_model.py   # Train the model
```

## 📱 Access URLs
- **Local**: http://localhost:5000
- **Network**: http://YOUR_IP:5000
- **Web**: https://your-vercel-app.vercel.app