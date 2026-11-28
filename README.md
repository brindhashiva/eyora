# EYORA — Eye-Oriented Responsive Access

A computer vision-based accessibility application that lets you control your
mouse cursor using eye movements through a standard webcam.  Built for
hands-free computer interaction — particularly useful for individuals with
physical disabilities or limited hand mobility.

---

## Project Status — Phase 2 (Gaze Tracking + Cursor Control)

| Capability | Status |
|---|---|
| Webcam capture pipeline | ✅ Working |
| Face detection (MediaPipe FaceLandmarker) | ✅ Working |
| Iris landmark tracking | ✅ Working |
| Real-time preview with FPS + status overlay | ✅ Working |
| Graceful error handling (no camera, face lost) | ✅ Working |
| Settings persistence (JSON) | ✅ Working |
| Test suite (151 tests) | ✅ Passing |
| **Gaze vector estimation from iris landmarks** | ✅ **Phase 2** |
| **One Euro Filter cursor smoothing** | ✅ **Phase 2** |
| **Gaze → screen coordinate mapping (affine)** | ✅ **Phase 2** |
| **5-point calibration system** | ✅ **Phase 2** |
| **Live cursor movement (Xlib / XWayland)** | ✅ **Phase 2** |
| **Blink-based left click (EAR + blendshape)** | ✅ **Phase 2** |
| **Long-blink tracking toggle** | ✅ **Phase 2** |
| **Failsafe corner escape** | ✅ **Phase 2** |
| Double-click, dwell-click, drag-and-drop | ⏳ Phase 3 |
| Scroll control via eye gestures | ⏳ Phase 3 |
| PySide6 control panel UI | ⏳ Phase 5 |

---

## Requirements

- **OS:** Linux (Ubuntu 22.04+), macOS 12+, Windows 10+
- **Python:** 3.9 – 3.14 (tested on Python 3.14.4)
- **Webcam:** Any V4L2-compatible USB or built-in camera
- **Display:** X11 or Wayland session (required for the preview window)
- **glibc:** 2.28+ (all modern Linux distros qualify)

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/brindhashiva/eyora.git
cd eyora
```

### 2. Create a virtual environment

**Standard (Python 3.9–3.12):**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Python 3.13+ on Ubuntu** (python3-venv may not be installed by default):
```bash
# Install the venv package first
sudo apt install python3.14-venv        # adjust version to match yours

python3 -m venv .venv
source .venv/bin/activate
```

**If `ensurepip` is unavailable** (observed on some Ubuntu 24.04+ installs):
```bash
python3 -m venv .venv --without-pip
curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python3
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Important:** Do NOT install `opencv-python` alongside `opencv-contrib-python`.
> They ship conflicting `cv2` packages.  `requirements.txt` already specifies
> the correct one; just follow the step above.

### 4. Download the face landmark model

The MediaPipe model bundle is not committed to the repo (3.6 MB binary).
Download it once:

```bash
curl -L "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
     -o assets/models/face_landmarker.task
```

---

## Running EYORA

Make sure your virtual environment is activated (`source .venv/bin/activate`),
then:

```bash
# Default — uses camera index 0
python run.py

# Or use the module form
python -m eyora

# Select a different camera
python run.py --camera 1

# Enable verbose debug logging
python run.py --verbose
```

**Controls inside the preview window:**

| Key | Action |
|---|---|
| `q` | Quit |
| `ESC` | Quit |
| `t` | Toggle eye tracking on/off |
| `c` | Run quick 1-point gaze calibration (2 seconds) |
| Window × button | Quit |
| Move to top-left corner | Failsafe — auto-pauses tracking |

---

## Project Structure

```
eyora/
├── eyora/                      # Main Python package
│   ├── __init__.py             # Package version and metadata
│   ├── __main__.py             # python -m eyora entry point
│   ├── app.py                  # Main application (Phase 2: full pipeline)
│   ├── camera.py               # Webcam capture module
│   ├── config.py               # Settings with JSON persistence
│   ├── detection.py            # MediaPipe face + iris landmark detection
│   ├── tracking/
│   │   ├── gaze.py             # Gaze vector estimation from iris landmarks
│   │   ├── smoothing.py        # EMA and One Euro Filter cursor smoothing
│   │   ├── blink.py            # Dual-channel blink detection state machine
│   │   └── calibration.py      # 5-point calibration + screen mapping
│   ├── control/
│   │   └── mouse.py            # Xlib cursor movement and click control
│   └── ui/                     # Phase 5: PySide6 control panel
├── tests/
│   ├── test_app.py             # FPSMeter unit tests
│   ├── test_camera.py          # Camera offline + live tests
│   ├── test_config.py          # Settings unit tests
│   ├── test_detection.py       # Detection + drawing helper tests
│   ├── test_gaze.py            # GazeEstimator tests
│   ├── test_smoothing.py       # EMA and OneEuroFilter tests
│   ├── test_blink.py           # BlinkDetector state machine tests
│   ├── test_calibration.py     # GazeScreenMapper + CalibrationSession
│   └── test_mouse.py           # MouseController offline + live tests
├── assets/
│   └── models/
│       └── face_landmarker.task   # MediaPipe model (not in git)
├── scripts/
│   └── download_models.py      # One-shot model download utility
├── run.py                      # Top-level launcher
├── requirements.txt            # Pinned runtime dependencies
└── .gitignore
```

---

## Running the Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run only offline tests (no camera needed — good for CI)
python -m pytest tests/ -v -k "not Live"

# Run a single file
python -m pytest tests/test_config.py -v
```

Expected output: **65 tests, 0 failures** (live tests auto-skip if webcam is absent).

---

## Configuration

EYORA stores user preferences in `~/.config/eyora/settings.json`.
The file is created automatically on first save with sensible defaults.

Key settings and their defaults:

| Setting | Default | Description |
|---|---|---|
| `camera_index` | `0` | Webcam device index |
| `camera_width` | `640` | Capture width (px) |
| `camera_height` | `480` | Capture height (px) |
| `camera_fps` | `30` | Target frame rate |
| `camera_mirror` | `true` | Horizontal flip (selfie view) |
| `detection_confidence` | `0.7` | Face detection threshold |
| `tracking_confidence` | `0.7` | Landmark tracking threshold |
| `show_landmarks` | `true` | Draw eye/face overlays |
| `show_fps` | `true` | Show FPS counter |
| `tracking_enabled` | `true` | Enable gaze tracking |
| `cursor_sensitivity` | `1.0` | Cursor speed multiplier (Phase 2) |
| `smoothing_factor` | `0.5` | Cursor smoothing 0–1 (Phase 2) |

To edit manually:
```bash
nano ~/.config/eyora/settings.json
```

---

## Troubleshooting

### "Could not open camera at index 0"

```bash
# List available video devices
ls -l /dev/video*

# Check if another app is using the camera (Zoom, browsers, etc.)
fuser /dev/video0

# Add yourself to the video group, then log out and back in
sudo usermod -aG video $USER

# Try a different index
python run.py --camera 1
```

### "Face landmarker model not found"

The model binary is not committed to git.  Re-download it:
```bash
curl -L "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" \
     -o assets/models/face_landmarker.task
```

### Low FPS (below 15)

- Close other camera-using applications.
- Reduce capture resolution: edit `camera_width`/`camera_height` in
  `~/.config/eyora/settings.json` (e.g., 320×240).
- On slow machines, the MediaPipe model may need a few seconds to warm up.

### "No module named cv2" / "No module named mediapipe"

You are outside the virtual environment.  Activate it first:
```bash
source .venv/bin/activate   # Linux/macOS
# or
.venv\Scripts\activate      # Windows
```

### Wayland: OpenCV window does not appear

```bash
# Force XWayland
export QT_QPA_PLATFORM=xcb
python run.py
```

### ImportError: opencv-python conflicts with opencv-contrib-python

Uninstall the plain package, then reinstall:
```bash
pip uninstall -y opencv-python
pip install --force-reinstall opencv-contrib-python==5.1.0.95
```

---

## Architecture Overview

```
run.py / python -m eyora
        │
        ▼
   eyora/app.py  (PreviewApp)
     │      │
     │      └─► eyora/config.py      (load settings)
     │
     ├─► eyora/camera.py             (Camera — OpenCV VideoCapture)
     │       reads BGR frames
     │
     └─► eyora/detection.py          (FaceDetector — MediaPipe Tasks API)
             processes frames
             returns DetectionResult
                 ├── 478 facial landmarks
                 ├── iris centres (left & right)
                 ├── eye contour points
                 └── 52 facial blendshapes (incl. blink scores)
```

Data flows from the camera → detector → overlay drawing → OpenCV window
at every frame.  Future phases insert gaze mapping and cursor control between
the detector output and the display loop.

---

## Technology Stack

| Component | Library | Version |
|---|---|---|
| Webcam capture | OpenCV (opencv-contrib-python) | 5.1.0 |
| Face/iris landmarks | MediaPipe FaceLandmarker | 1.2.3 |
| Numerical computing | NumPy | 2.5.5 |
| Cursor control (Linux) | python3-Xlib (via pyautogui) | 0.15 |
| Testing | pytest | latest |
| GUI (Phase 5) | PySide6 | planned |

---

## Development Roadmap

| Phase | Focus | Status |
|---|---|---|
| 1 | Foundation: camera, detection, preview | ✅ Complete |
| 2 | Gaze estimation, cursor mapping, smoothing, blink click | ✅ Complete |
| 3 | Dwell click, double-click, drag-and-drop, scroll | ⏳ Next |
| 4 | Full 5-point calibration wizard, sensitivity tuning | ⏳ Planned |
| 5 | PySide6 control panel UI | ⏳ Planned |
| 6 | Polish, packaging, documentation | ⏳ Planned |

---

## License

MIT License — see `LICENSE` for details.
