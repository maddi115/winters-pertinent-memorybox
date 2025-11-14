#!/bin/bash
cd "$(dirname "$0")"
mkdir -p audio

echo "🎤 Starting voice recording..."
echo "Press Ctrl+C to stop"
echo ""

ffmpeg -f pulse -i default \
  -ac 1 -ar 16000 \
  -c:a libopus -b:a 64k -application voip \
  -f segment \
  -segment_time 8 \
  -reset_timestamps 1 \
  -strftime 1 \
  "$PWD/audio/%Y-%m-%d_%H-%M-%S.ogg"
