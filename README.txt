================================================================================
                    LIVE VOICE MONITOR - HYBRID SYSTEM
================================================================================

A real-time voice transcription system combining Vosk (instant detection) 
and Whisper (accurate transcription) running in parallel.

FEATURES:
---------
* Real-time transcription with GPU acceleration
* Instant "Winter" marker detection (⚡ = Vosk detected)
* Audio preprocessing for webcam mics (C920 optimized)
* Parallel processing: Vosk + Whisper work simultaneously
* Color-coded confidence indicators
* Playback support for recorded segments
* Rolling buffer (keeps last 300 segments)

REQUIREMENTS:
-------------
* Ubuntu 24.04 (or similar Linux)
* NVIDIA GPU with CUDA support (tested on RTX 3050)
* Python 3.12
* Microphone input (PulseAudio)
* 8GB VRAM minimum

INSTALLATION:
-------------
Run the installation script:
    chmod +x installation.sh
    ./installation.sh

This will:
1. Create Python virtual environment
2. Install all dependencies
3. Download Vosk model (~40MB)
4. Set up directory structure

USAGE:
------
1. Start recording (Terminal 1):
    ./start_recording.sh

2. Start monitor (Terminal 2):
    ./start_monitor.sh

3. Speak into your microphone. Say "Winter" to mark important moments.

CONTROLS:
---------
↑/↓         - Navigate segments
PgUp/PgDn   - Jump 13 segments
Enter       - Play selected segment
q           - Quit

INDICATORS:
-----------
✓  = High confidence (>80%)
~  = Medium confidence (60-80%)
?  = Low confidence (<60%)
⚡ = Vosk detected "Winter" instantly
Green text = Both Vosk + Whisper detected (highest confidence)
Cyan text  = Whisper only detected

PERFORMANCE:
------------
Transcription: ~1-2 seconds per 8-second audio segment
Vosk detection: <0.2 seconds (instant)
Memory usage: ~4-5GB VRAM

TROUBLESHOOTING:
----------------
* Bad transcription quality: Check microphone, speak clearly
* Slow performance: Reduce beam_size in live_monitor.py
* GPU errors: Ensure CUDA drivers installed (nvidia-smi to check)
* No audio input: Check PulseAudio (pactl list sources)

FILES:
------
live_monitor.py       - Main monitoring script
start_recording.sh    - Starts FFmpeg recording
start_monitor.sh      - Starts the monitor
installation.sh       - Setup script
requirements.txt      - Python dependencies
README.txt           - This file
vosk-model/          - Vosk model (downloaded during install)
audio/               - Recorded segments (auto-created)

CREDITS:
--------
* Whisper: OpenAI
* faster-whisper: Guillaume Klein
* Vosk: Alpha Cephei
* Built with Terry Davis spirit

VERSION: 1.0
DATE: November 2025
================================================================================
