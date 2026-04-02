#!/bin/bash
# TokenForge Setup — Linux/Mac
set -e
cd "$(dirname "$0")"

echo "=== TokenForge Setup ==="
echo ""

# Check Python
if ! command -v python3 &>/dev/null; then
    echo "ERROR: python3 not found. Install Python 3.9+ first."
    exit 1
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi
source venv/bin/activate

# Install PyTorch (CPU version — smaller download)
echo "Installing PyTorch (CPU)..."
pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install other dependencies
echo "Installing dependencies..."
pip install --quiet -r requirements.txt

# Clone Depth-Anything-V2 if not present
if [ ! -d "Depth-Anything-V2" ]; then
    echo "Cloning Depth-Anything-V2..."
    git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2.git
fi

# Download model checkpoint (vits — 95MB, smallest)
CKPT_DIR="Depth-Anything-V2/checkpoints"
CKPT_FILE="$CKPT_DIR/depth_anything_v2_vits.pth"
mkdir -p "$CKPT_DIR"
if [ ! -f "$CKPT_FILE" ]; then
    echo "Downloading depth model (95MB)..."
    curl -L -o "$CKPT_FILE" \
        "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth"
fi

echo ""
echo "=== Setup complete! ==="
echo "Run ./start.sh to launch TokenForge"
