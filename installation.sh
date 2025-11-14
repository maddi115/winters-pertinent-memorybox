#!/bin/bash
set -e

echo "=========================================="
echo "  LIVE VOICE MONITOR - INSTALLATION"
echo "=========================================="
echo ""

# Check if running on Ubuntu/Debian
if ! command -v apt &> /dev/null; then
    echo "❌ Error: This script requires apt (Ubuntu/Debian)"
    exit 1
fi

# Check for NVIDIA GPU
if ! command -v nvidia-smi &> /dev/null; then
    echo "⚠️  Warning: nvidia-smi not found. GPU acceleration may not work."
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo "📦 Installing system dependencies..."
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip ffmpeg pulseaudio-utils wget unzip

echo ""
echo "🐍 Creating Python virtual environment..."
python3.12 -m venv .venv
source .venv/bin/activate

echo ""
echo "📚 Installing Python packages..."
pip install --upgrade pip
pip install -r requirements.txt --break-system-packages

echo ""
echo "🎙️  Downloading Vosk model (~40MB)..."
if [ ! -d "vosk-model" ]; then
    wget -q --show-progress https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
    unzip -q vosk-model-small-en-us-0.15.zip
    mv vosk-model-small-en-us-0.15 vosk-model
    rm vosk-model-small-en-us-0.15.zip
    echo "✓ Vosk model downloaded"
else
    echo "✓ Vosk model already exists"
fi

echo ""
echo "📁 Creating directories..."
mkdir -p audio

echo ""
echo "🔧 Setting up startup scripts..."
chmod +x start_recording.sh start_monitor.sh

echo ""
echo "=========================================="
echo "  ✓ INSTALLATION COMPLETE!"
echo "=========================================="
echo ""
echo "NEXT STEPS:"
echo "1. Terminal 1: ./start_recording.sh"
echo "2. Terminal 2: ./start_monitor.sh"
echo "3. Speak into your mic and say 'Winter' to mark moments!"
echo ""
echo "See README.txt for full documentation."
