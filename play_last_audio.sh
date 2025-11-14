#!/usr/bin/env bash
set -e

# always run from the script's folder
cd "$(dirname "$0")"

# find newest file in ./audio (any extension)
last_file=$(ls -1t audio/* 2>/dev/null | head -n 1 || true)

if [ -z "$last_file" ]; then
  echo "No audio files found in ./audio"
  exit 1
fi

echo "Playing: $last_file"
ffplay -nodisp -autoexit "$last_file"
