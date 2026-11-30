# Real-Time Computer Vision & Pose Tracking Pipeline

A modular real-time video processing and pose analysis pipeline built in Python using **OpenCV**, **MediaPipe Tasks (`PoseLandmarker`)**, and **NumPy**. It captures live camera feeds, video files, or network streams, applies preprocessing and Region-of-Interest (ROI) cropping, computes visibility-gated joint angles and exercise repetitions, and renders live skeleton, status, and FPS overlays.

---

## Project Structure

```text
pose-tracking-pipeline/
├── src/
│   ├── __init__.py        # Package marker
│   ├── capture.py         # VideoCaptureStream with error handling & reconnect support
│   ├── preprocess.py      # Aspect-ratio resizing, ROI cropping, BGR/RGB/Grayscale helpers
│   ├── pose_detector.py   # MediaPipe PoseLandmarker wrapper, angle math & RepCounterState
│   ├── visualizer.py      # Skeleton drawing, ROI box, FPSTracker & status HUD
│   └── main.py            # CLI entry point, loop pacing & window lifecycle handling
├── test/                  # (or tests/) Pytest unit tests for angles, ROI, visibility & reps
│   └── test_pipeline_logic.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python.exe -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download a MediaPipe Pose Landmarker Model

Download the `pose_landmarker_lite.task` bundle into the project root (or pass any `.task` file path via `--model`):

```powershell
curl.exe -L -o pose_landmarker_lite.task [https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task)
```

---

## Running the Pipeline

Run from the project root using `python -m src.main`:

```powershell
python -m src.main --source 0 --model pose_landmarker_lite.task --width 480 --roi 0.15,0.05,0.85,0.95 --draw-roi
```

### Common CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--source` | `0` | Webcam index (e.g., `0`), video file path, or stream URL (`rtsp://`, `http://`, etc.) |
| `--model` | `pose_landmarker_lite.task` | Path to MediaPipe `PoseLandmarker` `.task` model file |
| `--width` | `480` | Target processing width in pixels (aspect ratio preserved) |
| `--target-fps` | `30.0` | Target loop pacing rate (`<= 0` runs uncapped) |
| `--exercise` | `squat` | Exercise state machine (`squat` tracks knee angles; `curl` tracks elbow angles) |
| `--roi` | `None` | Normalized ROI box `x1,y1,x2,y2` in `[0.0, 1.0]` (e.g., `0.15,0.05,0.85,0.95`) |
| `--draw-roi` | `False` | Draws the active ROI rectangle on the output frame |
| `--no-angles` | `False` | Disables joint angle computation and angle HUD readouts |
| `--reconnect` | `False` | Attempts reconnection on live camera/stream read failures |
| `--window-name` | `Pose Tracking Pipeline` | OpenCV window title |

### Controls & Exiting

* Press **`q`** or **`ESC`** while the OpenCV window is focused, click the window's **Close (`X`)** button, or press **`Ctrl+C`** in the terminal to exit cleanly and release camera/GUI resources.

---

## Key Reliability & Accuracy Features

* **Visibility & In-Frame Gating:** Joint angles and exercise reps are only calculated when required body landmarks pass confidence and ROI bounds checks—preventing false angles or rep counts when only the face/head is visible.
* **Resilient Stream Handling:** `VideoCaptureStream` tracks consecutive empty/failed reads, distinguishes local video EOF from live streams, supports optional reconnection, and releases `cv2.VideoCapture` on exit.
* **Smooth FPS & Window Controls:** Uses exponential smoothing (`FPSTracker`) and a resizable `cv2.WINDOW_NORMAL` window with visibility checks so minimize, maximize, and close actions remain responsive.

---

## Running Unit Tests

```powershell
python -m pytest -v
```

---

## Git Setup Notes

Keep local environments, caches, and model binaries out of version control using `.gitignore` (`.venv/`, `__pycache__/`, `.pytest_cache/`, `*.task`, `*.mp4`, etc.). If `.venv/` was ever staged earlier, untrack it without deleting the local folder[cite: 5]:

```powershell
git rm -r --cached .venv .pytest_cache
git status --ignored
```