from flask import Flask, render_template_string, jsonify

app = Flask(__name__)

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Sign Language Detection 🖐️</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }
        .container { max-width: 900px; margin: 0 auto; background: white; padding: 30px; border-radius: 20px; box-shadow: 0 20px 40px rgba(0,0,0,0.1); }
        h1 { text-align: center; color: #333; margin-bottom: 30px; }
        .camera-section { background: #f8f9fa; padding: 20px; border-radius: 15px; margin: 20px 0; }
        .video-container { position: relative; background: #000; border-radius: 10px; overflow: hidden; margin: 20px 0; }
        #video { width: 100%; height: auto; display: block; }
        .controls { text-align: center; margin: 15px 0; }
        .btn { background: #667eea; color: white; padding: 12px 24px; border: none; border-radius: 25px; cursor: pointer; margin: 5px; font-weight: 600; }
        .btn:hover { background: #5a6fd8; }
        .btn.stop { background: #f44336; }
        .btn.stop:hover { background: #d32f2f; }
        .status { padding: 10px; margin: 10px 0; border-radius: 8px; text-align: center; font-weight: bold; }
        .status.active { background: #d4edda; color: #155724; }
        .status.inactive { background: #f8d7da; color: #721c24; }
        .signs { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 15px; margin-top: 20px; }
        .sign-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 15px; text-align: center; }
        .hidden { display: none; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🖐️ Sign Language Detection</h1>
        
        <div class="camera-section">
            <h3>📹 Camera Access</h3>
            <div class="status inactive" id="status">Camera Off</div>
            
            <div class="video-container">
                <video id="video" autoplay muted playsinline></video>
                <canvas id="canvas" class="hidden"></canvas>
            </div>
            
            <div class="controls">
                <button class="btn" id="startBtn" onclick="startCamera()">Start Camera</button>
                <button class="btn stop hidden" id="stopBtn" onclick="stopCamera()">Stop Camera</button>
                <button class="btn" onclick="captureFrame()">Capture Frame</button>
            </div>
            
            <p><strong>Note:</strong> This uses your browser\'s camera directly. No server processing for privacy.</p>
        </div>
        
        <div class="camera-section">
            <h3>📋 Supported Signs</h3>
            <div class="signs">
                <div class="sign-card">👋 Hello</div>
                <div class="sign-card">🙏 Thank You</div>
                <div class="sign-card">❤️ I Love You</div>
                <div class="sign-card">✅ Yes</div>
                <div class="sign-card">❌ No</div>
            </div>
        </div>
        
        <div class="camera-section">
            <h3>🚀 Full AI Detection</h3>
            <p>For complete sign language detection with AI:</p>
            <p>1. Clone: <code>git clone [your-repo]</code></p>
            <p>2. Install: <code>pip install -r requirements_web.txt</code></p>
            <p>3. Run: <code>python app.py</code></p>
        </div>
    </div>

    <script>
        let stream = null;
        const video = document.getElementById(\'video\');
        const status = document.getElementById(\'status\');
        const startBtn = document.getElementById(\'startBtn\');
        const stopBtn = document.getElementById(\'stopBtn\');
        
        async function startCamera() {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ 
                    video: { 
                        width: { ideal: 640 }, 
                        height: { ideal: 480 },
                        facingMode: \'user\'
                    } 
                });
                
                video.srcObject = stream;
                status.textContent = \'Camera Active\';
                status.className = \'status active\';
                startBtn.classList.add(\'hidden\');
                stopBtn.classList.remove(\'hidden\');
                
            } catch (err) {
                console.error(\'Camera error:\', err);
                status.textContent = \'Camera Access Denied\';
                status.className = \'status inactive\';
                alert(\'Camera access denied. Please allow camera permissions.\');
            }
        }
        
        function stopCamera() {
            if (stream) {
                stream.getTracks().forEach(track => track.stop());
                stream = null;
                video.srcObject = null;
            }
            
            status.textContent = \'Camera Off\';
            status.className = \'status inactive\';
            startBtn.classList.remove(\'hidden\');
            stopBtn.classList.add(\'hidden\');
        }
        
        function captureFrame() {
            if (!stream) {
                alert(\'Please start camera first\');
                return;
            }
            
            const canvas = document.getElementById(\'canvas\');
            const ctx = canvas.getContext(\'2d\');
            
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            ctx.drawImage(video, 0, 0);
            
            // Download captured frame
            const link = document.createElement(\'a\');
            link.download = `capture-${Date.now()}.png`;
            link.href = canvas.toDataURL();
            link.click();
        }
        
        // Check camera support
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            status.textContent = \'Camera not supported in this browser\';
            startBtn.disabled = true;
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/prediction')
def get_prediction():
    return jsonify({
        'prediction': "Client-side camera active",
        'confidence': 0.0,
        'camera_active': True
    })