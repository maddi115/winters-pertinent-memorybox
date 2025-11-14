#!/bin/bash
cd "$(dirname "$0")"

# Check if venv exists
if [ ! -d ".venv" ]; then
    echo "❌ Virtual environment not found. Run ./installation.sh first"
    exit 1
fi

# Activate venv
source .venv/bin/activate

# Check CUDA
if nvidia-smi &> /dev/null; then
    export CUDA_HOME=/usr/local/cuda
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
    export PATH=$CUDA_HOME/bin:$PATH
    echo "CUDA libraries configured"
fi

# Run monitor
python3 live_monitor.py
