#!/bin/bash
# TokenForge Launcher — Linux/Mac
cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "Run ./setup.sh first!"
    exit 1
fi

source venv/bin/activate
echo "Starting TokenForge on http://localhost:5070"
echo "Press Ctrl+C to stop"
python web_app.py
