#!/bin/bash

echo "🚀 Starting Sign Language Detection Project..."
echo

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python not found! Please install Python 3.9+"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "sign_env" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv sign_env
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source sign_env/bin/activate

# Install dependencies
echo "📥 Installing dependencies..."
pip install -r requirements_web.txt

# Check if model exists
if [ ! -f "sign_language_model.h5" ]; then
    echo "⚠️  Model file not found!"
    echo "Please train your model first:"
    echo "1. python collect_data.py"
    echo "2. python train_model.py"
    read -p "Press enter to continue..."
fi

# Start the application
echo "🚀 Starting application..."
echo "🌐 Opening http://localhost:5000"
python app.py