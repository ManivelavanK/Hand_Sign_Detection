import os
import sys

# Environment configuration
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import tensorflow as tf
from cvzone.HandTrackingModule import HandDetector
import math
from collections import deque, Counter
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "sign_language_model.h5")
DATA_DIR = os.path.join(BASE_DIR, "Data")
IMG_SIZE = 224
OFFSET = 20
WHITE_BG_SIZE = 300
CONFIDENCE_THRESHOLD = 0.7

# Global variables
model = None
labels = []
detector = None
prediction_buffer = deque(maxlen=5)

def initialize_model():
    """Initialize the ML model and detector"""
    global model, labels, detector
    
    try:
        # Check if model exists
        if not os.path.exists(MODEL_PATH):
            logger.error(f"Model file not found at {MODEL_PATH}")
            logger.error("Please train the model first using: python train_model.py")
            return False
        
        # Check if Data directory exists
        if not os.path.exists(DATA_DIR):
            logger.error(f"Data directory not found at {DATA_DIR}")
            return False
        
        # Load labels
        labels = sorted([d for d in os.listdir(DATA_DIR) 
                        if os.path.isdir(os.path.join(DATA_DIR, d))])
        
        if not labels:
            logger.error("No gesture folders found in Data directory")
            return False
        
        logger.info(f"Found {len(labels)} gesture classes: {labels}")
        
        # Load model
        logger.info("Loading model...")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        logger.info("Model loaded successfully")
        
        # Initialize hand detector
        detector = HandDetector(maxHands=1, detectionCon=0.8)
        logger.info("Hand detector initialized")
        
        return True
        
    except Exception as e:
        logger.error(f"Error initializing model: {e}")
        return False

class VideoCamera:
    def __init__(self):
        self.video = None
        self.current_prediction = "Camera Off"
        self.confidence = 0.0
        self.is_active = False
        self.frame_count = 0
        
    def start_camera(self):
        """Start the camera"""
        if not self.is_active:
            try:
                self.video = cv2.VideoCapture(0)
                if not self.video.isOpened():
                    logger.error("Failed to open camera")
                    return False
                self.is_active = True
                self.current_prediction = "No Hand"
                logger.info("Camera started successfully")
                return True
            except Exception as e:
                logger.error(f"Error starting camera: {e}")
                return False
        return False
        
    def stop_camera(self):
        """Stop the camera"""
        if self.is_active and self.video:
            try:
                self.video.release()
                self.video = None
                self.is_active = False
                self.current_prediction = "Camera Off"
                logger.info("Camera stopped")
                return True
            except Exception as e:
                logger.error(f"Error stopping camera: {e}")
                return False
        return False
        
    def __del__(self):
        """Cleanup on deletion"""
        if self.video:
            self.video.release()
        
    def get_frame(self):
        """Get a frame from the camera and process it"""
        if not self.is_active or not self.video:
            return None, "Camera Off", 0.0
        
        try:
            success, frame = self.video.read()
            if not success:
                return None, "No Hand", 0.0
            
            self.frame_count += 1
            frame = cv2.flip(frame, 1)
            hands, frame = detector.findHands(frame, draw=True)
            
            prediction = "No Hand"
            confidence = 0.0
            
            if hands and model:
                hand = hands[0]
                x, y, w, h = hand['bbox']
                y1 = max(0, y - OFFSET)
                y2 = min(frame.shape[0], y + h + OFFSET)
                x1 = max(0, x - OFFSET)
                x2 = min(frame.shape[1], x + w + OFFSET)
                
                img_crop = frame[y1:y2, x1:x2]
                if img_crop.size > 0:
                    img_white = np.ones((WHITE_BG_SIZE, WHITE_BG_SIZE, 3), np.uint8) * 255
                    aspect_ratio = h / w
                    
                    if aspect_ratio > 1:
                        k = WHITE_BG_SIZE / h
                        new_w = math.ceil(k * w)
                        resized = cv2.resize(img_crop, (new_w, WHITE_BG_SIZE))
                        w_gap = (WHITE_BG_SIZE - new_w) // 2
                        img_white[:, w_gap:w_gap + new_w] = resized
                    else:
                        k = WHITE_BG_SIZE / w
                        new_h = math.ceil(k * h)
                        resized = cv2.resize(img_crop, (WHITE_BG_SIZE, new_h))
                        h_gap = (WHITE_BG_SIZE - new_h) // 2
                        img_white[h_gap:h_gap + new_h, :] = resized
                    
                    model_input = cv2.resize(img_white, (IMG_SIZE, IMG_SIZE))
                    model_input = model_input.astype(np.float32) / 255.0
                    model_input = np.expand_dims(model_input, axis=0)
                    
                    preds = model.predict(model_input, verbose=0)
                    confidence = float(np.max(preds))
                    class_idx = np.argmax(preds)
                    
                    if confidence > CONFIDENCE_THRESHOLD:
                        prediction_buffer.append(labels[class_idx])
                    else:
                        prediction_buffer.append("Unknown")
            
            if prediction_buffer:
                prediction = Counter(prediction_buffer).most_common(1)[0][0]
            
            self.current_prediction = prediction
            self.confidence = confidence
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame = buffer.tobytes()
            return frame, prediction, confidence
            
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            return None, "Error", 0.0

# Initialize camera
camera = VideoCamera()

def generate_frames():
    """Generate frames for video streaming"""
    while True:
        try:
            if camera.is_active:
                frame, _, _ = camera.get_frame()
                if frame is not None:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            else:
                # Send placeholder frame when camera is off
                placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, 'Camera Off - Click Start Camera', (120, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                ret, buffer = cv2.imencode('.jpg', placeholder)
                frame = buffer.tobytes()
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.03)  # ~30 FPS
        except Exception as e:
            logger.error(f"Error in frame generation: {e}")
            time.sleep(0.1)

@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/prediction')
def get_prediction():
    """Get current prediction"""
    return jsonify({
        'prediction': camera.current_prediction,
        'confidence': round(camera.confidence, 2),
        'timestamp': int(time.time() * 1000),
        'camera_active': camera.is_active,
        'frame_count': camera.frame_count
    })

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'camera_active': camera.is_active,
        'labels': labels
    })

@app.route('/camera/start', methods=['POST'])
def start_camera():
    """Start the camera"""
    success = camera.start_camera()
    return jsonify({
        'success': success, 
        'status': 'Camera started' if success else 'Failed to start camera'
    })

@app.route('/camera/stop', methods=['POST'])
def stop_camera():
    """Stop the camera"""
    success = camera.stop_camera()
    return jsonify({
        'success': success, 
        'status': 'Camera stopped' if success else 'Camera already stopped'
    })

@app.route('/camera/status')
def camera_status():
    """Get camera status"""
    return jsonify({'active': camera.is_active})

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal error: {error}")
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Initialize model before starting server
    if not initialize_model():
        logger.error("Failed to initialize model. Exiting...")
        sys.exit(1)
    
    # Get port from environment or use default
    port = int(os.environ.get('PORT', 5000))
    
    logger.info(f"Starting server on port {port}...")
    logger.info(f"Open http://localhost:{port} in your browser")
    
    # Run the app
    app.run(
        debug=False,
        host='0.0.0.0',
        port=port,
        threaded=True
    )
