# Cinematic Video Subject Disappearence VFX Pipeline (Apple Silicon Optimized)

This repository contains high-performance Python scripts that extract moving subjects from video using **Ultralytics YOLOv8** and apply complex, physics-based visual effects (like a Thanos Snap or Volumetric Smoke Dissolve). 

It is strictly optimized for macOS, utilizing native **Metal Performance Shaders (MPS)** to run heavily parallelized AI math and particle physics directly on Apple Silicon (M1/M2/M3/M4) GPU cores.

## Prerequisites
* **OS:** macOS
* **Hardware:** Apple Silicon (M1/M2/M3/M4) highly recommended.
* **Python:** Version 3.11 or newer.

## 🛠️ Installation & Setup
1. Clone this repo
2. Create and activate a clean virtual environment:
```bash
# Create the environment
python3 -m venv venv

# Activate it (you must do this every time you open a new terminal)
source venv/bin/activate
```

3. Install the required dependencies:
Because this relies on native PyTorch MPS integration, standard pip packages work perfectly out of the box.
```bash
pip install ultralytics opencv-python imageio imageio-ffmpeg tqdm numpy
```

## Usage
1. Place your input video as `video.mp4` in this folder.
2. Execute the script.
```bash
python smoke_effect.py
```

3. Output will be `random_snap.mp4`.