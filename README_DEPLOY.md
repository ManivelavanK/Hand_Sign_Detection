# 🖐️ Sign Language Detection - Production Ready

Real-time hand gesture recognition using TensorFlow and OpenCV.

## 🚀 Quick Deploy (2 Minutes)

### Step 1: Start App
```bash
# Double-click this file:
DEPLOY_NOW.bat
```

### Step 2: Get Public Link
1. Download ngrok: https://ngrok.com/download
2. Run: `ngrok http 5000`
3. Copy your link: `https://xxx.ngrok-free.app`
4. Share it with anyone!

**That's it!** Your app is now live with a public link! 🎉

---

## 📚 Documentation

- **[QUICK_START.md](QUICK_START.md)** - 3-step deployment guide
- **[DEPLOYMENT_SUMMARY.md](DEPLOYMENT_SUMMARY.md)** - Complete overview
- **[DEPLOY_INSTRUCTIONS.md](DEPLOY_INSTRUCTIONS.md)** - Detailed instructions
- **[HOW_TO_RUN.md](HOW_TO_RUN.md)** - Local development guide

---

## ✨ Features

- 🎯 Real-time hand gesture detection
- 🖐️ 5 sign language gestures (Hello, Thank You, I Love You, Yes, No)
- 🤖 TensorFlow + MobileNetV2 transfer learning
- 📹 Live webcam integration
- 🌐 Web-based interface
- 📊 Confidence scoring
- ⚡ ~30 FPS performance

---

## 🛠️ Tech Stack

- **Backend:** Flask, Python
- **ML:** TensorFlow, OpenCV, CVZone
- **Frontend:** HTML, CSS, JavaScript
- **Deployment:** ngrok, Render.com

---

## 📦 Project Structure

```
SignLanguageDetection/
├── app.py                      # Main application
├── train_model.py              # Model training
├── collect_data.py             # Data collection
├── sign_language_model.h5      # Trained model
├── Data/                       # Training images
├── templates/                  # HTML templates
├── static/                     # CSS/JS files
├── DEPLOY_NOW.bat             # One-click deploy
└── requirements_production.txt # Dependencies
```

---

## 🎯 Supported Gestures

| Gesture | Emoji | Description |
|---------|-------|-------------|
| Hello | 👋 | Wave gesture |
| Thank You | 🙏 | Gratitude sign |
| I Love You | ❤️ | Love gesture |
| Yes | ✅ | Affirmative sign |
| No | ❌ | Negative sign |

---

## 💻 Local Development

```bash
# Install dependencies
pip install -r requirements_production.txt

# Collect data (optional)
python collect_data.py

# Train model (optional)
python train_model.py

# Run app
python app.py
```

Open: http://localhost:5000

---

## 🌐 Deployment Options

### Option 1: ngrok (Recommended)
- ✅ Public link in 2 minutes
- ✅ Real webcam access
- ✅ Free tier available
- ⏱️ Temporary link

### Option 2: Local Network
- ✅ Instant setup
- ✅ Real webcam access
- ✅ Completely free
- 📍 Local network only

### Option 3: Render.com
- ✅ Permanent link
- ✅ Free hosting
- ❌ No real webcam
- 🎨 Portfolio-ready

---

## 📊 Model Performance

- **Architecture:** MobileNetV2 (Transfer Learning)
- **Input Size:** 224x224
- **Classes:** 5 gestures
- **Confidence Threshold:** 70%
- **Training:** 15 epochs initial + 10 epochs fine-tuning

---

## 🎓 For Presentation

1. Run `DEPLOY_NOW.bat`
2. Start ngrok: `ngrok http 5000`
3. Share your public link
4. Demo live detection
5. Show code and explain

---

## 🐛 Troubleshooting

**Model not found?**
```bash
python train_model.py
```

**Camera not working?**
- Allow camera permissions
- Close other apps using camera

**Port in use?**
```bash
set PORT=8080
python app.py
```

---

## 📞 Quick Commands

```bash
# Deploy
DEPLOY_NOW.bat

# Get public link
ngrok http 5000

# Test locally
http://localhost:5000

# Health check
http://localhost:5000/health
```

---

## ✅ Production Checklist

- [x] Error handling
- [x] Logging
- [x] Production config
- [x] Deployment scripts
- [x] Documentation
- [x] Requirements file
- [x] Health check endpoint
- [x] Relative paths
- [x] Environment variables

---

## 🎉 Ready to Deploy!

Your project is production-ready. Just run:

```bash
DEPLOY_NOW.bat
```

Then follow the ngrok instructions to get your public link!

---

## 📄 License

MIT License - Feel free to use for your projects!

---

## 👨‍💻 Author

Created as a sign language detection system using modern ML techniques.

---

**🚀 Deploy now and share your link!**
