# TokenForge

Create custom 3D-printable tokens and coins from images. Upload an image, remove the background, shape the outline, add embossed relief, and export a ready-to-print STL file.

## Features

- **Background removal** — automatic chroma key and edge detection
- **Mask editing** — paint to add/subtract from the token outline
- **Depth AI emboss** — use AI depth estimation for realistic 3D relief, or use image brightness
- **Dome shape** — smooth curved surface from edge to center, like a real coin
- **Edge ring** — raised rim around the perimeter with rounded profile
- **Edge chamfer** — smooth rounded edges on the token
- **Mirror bottom** — same design on both sides
- **Configurable dimensions** — width, thickness, dome height, ring size, all in mm

## Quick Start

### Windows
1. Install [Python 3.9+](https://www.python.org/downloads/) (check "Add Python to PATH")
2. Install [Git](https://git-scm.com/download/win)
3. Open a terminal in this folder and run:
   ```
   setup.bat
   ```
4. Launch:
   ```
   start.bat
   ```
5. Open http://localhost:5070 in your browser

### Linux / Mac
1. Make sure `python3`, `git`, and `curl` are installed
2. Run:
   ```bash
   chmod +x setup.sh start.sh
   ./setup.sh
   ```
3. Launch:
   ```bash
   ./start.sh
   ```
4. Open http://localhost:5070 in your browser

## How to Use

1. **Upload** an image of what you want on your token
2. **Remove Background** — click the button (or skip if already transparent)
3. **Edit Mask** — paint to refine the token outline
4. **Export STL** — configure dimensions and features:
   - Set width and thickness in mm
   - Enable dome, edge ring, mirror bottom
   - Optionally upload an emboss image for surface relief
   - Download the STL file
5. **Print** — open the STL in your slicer (Cura, PrusaSlicer, etc.)

## Requirements

- Python 3.9+
- ~2GB disk space (dependencies + model)
- ~2GB RAM minimum
- GPU optional (CPU works, just slower for depth AI)

## GPU Support

The setup installs CPU-only PyTorch by default. For faster depth AI inference with an NVIDIA GPU:

```bash
# After running setup, activate venv and reinstall torch with CUDA:
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```
