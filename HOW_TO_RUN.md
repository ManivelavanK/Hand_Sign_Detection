# 🚀 How to Run the Hand Sign Detection Project

## 📋 Prerequisites

- **Python 3.8 - 3.11** (Python 3.12+ may have compatibility issues)
- **Webcam** (built-in or external)
- **Windows OS** (current setup)
- **Minimum 2GB free disk space** (for dataset and model)

---

## ⚡ Quick Start (If Model Already Exists)

If you already have `sign_language_model.h5` and the `Data/` folder:

```bash
# 1. Activate virtual environment
sign_env\Scripts\activate

# 2. Run the web application
python app.py
```

Then open: **http://localhost:5000**

---

## 🔧 Complete Setup (From Scratch)

### Step 1: Install Python Dependencies

```bash
# Create virtual environment (if not exists)
python -m venv sign_env

# Activate virtual environment
sign_env\Scripts\activate

# Install all required packages
pip install opencv-python
pip install cvzone
pip install mediapipe
pip install tensorflow==2.12.0
pip install numpy
pip install flask
```

**Or install from requirements file:**
```bash
pip install -r requirements.txt
```

---

### Step 2: Collect Training Data

You need to collect images for each gesture (at least 100-300 images per gesture).

**For each gesture, follow these steps:**

#### 2.1 Edit `collect_data.py`
Open `collect_data.py` and change the GESTURE variable:

```python
GESTURE = "Hi"  # Change to: "Hi", "Thankyou", "iloveyou", "Yes", "No"
```

#### 2.2 Run Data Collection
```bash
python collect_data.py
```

**Instructions:**
- Show your hand gesture to the webcam
- Press **'s'** to save each image (collect 100-300 images)
- Vary your hand position, distance, angle, and lighting
- Press **'q'** when done

#### 2.3 Repeat for All Gestures
Repeat steps 2.1-2.2 for all 5 gestures:
- `Hi`
- `Thankyou`
- `iloveyou`
- `Yes`
- `No`

**Expected folder structure:**
```
Data/
├── Hi/
│   ├── Image_1234567890.jpg
│   ├── Image_1234567891.jpg
│   └── ...
├── Thankyou/
├── iloveyou/
├── Yes/
└── No/
```

---

### Step 3: Train the Model

Once you have collected data for all gestures:

```bash
python train_model.py
```

**What happens:**
- Loads images from `Data/` folder
- Trains using MobileNetV2 transfer learning
- Initial training: 15 epochs
- Fine-tuning: 10 epochs
- Saves model as `sign_language_model.h5`

**Training time:** 10-30 minutes (depends on your CPU/GPU)

---

### Step 4: Run the Web Application

```bash
python app.py
```

**Output:**
```
 * Running on http://127.0.0.1:5000
```

Open your browser and go to: **http://localhost:5000**

---

## 🎮 Using the Web Application

1. **Click "Start Camera"** button
2. **Show hand gestures** to the webcam
3. **See real-time predictions** with confidence scores
4. **Click "Stop Camera"** when done

**Supported Gestures:**
- 👋 Hello (Hi)
- 🙏 Thank You
- ❤️ I Love You
- ✅ Yes
- ❌ No

---

## 🐛 Troubleshooting

### Issue: "No module named 'cv2'"
```bash
pip install opencv-python
```

### Issue: "No module named 'cvzone'"
```bash
pip install cvzone mediapipe
```

### Issue: "TensorFlow not found"
```bash
pip install tensorflow==2.12.0
```

### Issue: "Camera not opening"
- Check if another application is using the webcam
- Try changing camera index in `app.py`: `cv2.VideoCapture(1)` instead of `0`

### Issue: "Model file not found"
- Make sure you ran `train_model.py` first
- Check if `sign_language_model.h5` exists in the project folder

### Issue: "Data folder not found"
- Create the Data folder and collect images using `collect_data.py`
- Ensure folder structure matches the expected format

### Issue: Low accuracy
- Collect more training images (300+ per gesture)
- Ensure good lighting during data collection
- Vary hand positions and angles during collection
- Retrain the model with more data

---

## 📁 Project Files Overview

| File | Purpose |
|------|---------|
| `collect_data.py` | Collect training images for each gesture |
| `train_model.py` | Train the deep learning model |
| `app.py` | Flask web application (main file) |
| `detect_signs.py` | Standalone detection script (no web UI) |
| `sign_language_model.h5` | Trained model (generated after training) |
| `Data/` | Training images folder |
| `templates/index.html` | Web interface HTML |
| `static/style.css` | Web interface styling |

---

## 🎯 Complete Workflow Summary

```
1. Setup Environment
   ↓
2. Collect Data (100-300 images per gesture × 5 gestures)
   ↓
3. Train Model (python train_model.py)
   ↓
4. Run Web App (python app.py)
   ↓
5. Test with Webcam
```

---

## 💡 Tips for Best Results

**Data Collection:**
- Collect at least 200-300 images per gesture
- Use different lighting conditions
- Vary hand distance from camera (near and far)
- Try different angles and rotations
- Use both left and right hands

**Training:**
- More data = better accuracy
- Training takes time, be patient
- GPU will speed up training significantly

**Detection:**
- Use good lighting
- Keep hand clearly visible
- Maintain steady hand position
- Wait for confidence score above 70%

---

## 🔄 Alternative: Run Standalone Detection

If you don't want the web interface:

```bash
python detect_signs.py
```

This opens a simple OpenCV window with real-time detection.

---

## 📞 Need Help?

If you encounter issues:
1. Check that all dependencies are installed
2. Verify Python version (3.8-3.11)
3. Ensure webcam is working
4. Check that model file exists
5. Verify Data folder structure

---

## ✅ Success Checklist

- [ ] Python 3.8-3.11 installed
- [ ] Virtual environment activated
- [ ] All dependencies installed
- [ ] Data collected for all 5 gestures (100+ images each)
- [ ] Model trained successfully (`sign_language_model.h5` exists)
- [ ] Web app running on http://localhost:5000
- [ ] Camera working and detecting gestures

---

**You're all set! Enjoy your Hand Sign Detection project! 🎉**
