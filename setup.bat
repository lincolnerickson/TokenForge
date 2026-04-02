@echo off
REM TokenForge Setup — Windows
cd /d "%~dp0"

echo === TokenForge Setup ===
echo.

REM Check Python
where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: python not found. Install Python 3.9+ from python.org
    echo Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)

REM Create virtual environment
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)
call venv\Scripts\activate.bat

REM Install PyTorch CPU
echo Installing PyTorch (CPU)...
pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu

REM Install other dependencies
echo Installing dependencies...
pip install --quiet -r requirements.txt

REM Clone Depth-Anything-V2 if not present
if not exist "Depth-Anything-V2" (
    echo Cloning Depth-Anything-V2...
    git clone --depth 1 https://github.com/DepthAnything/Depth-Anything-V2.git
)

REM Download model checkpoint
set CKPT_DIR=Depth-Anything-V2\checkpoints
set CKPT_FILE=%CKPT_DIR%\depth_anything_v2_vits.pth
if not exist "%CKPT_DIR%" mkdir "%CKPT_DIR%"
if not exist "%CKPT_FILE%" (
    echo Downloading depth model (95MB)...
    curl -L -o "%CKPT_FILE%" "https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_vits.pth"
)

echo.
echo === Setup complete! ===
echo Run start.bat to launch TokenForge
pause
