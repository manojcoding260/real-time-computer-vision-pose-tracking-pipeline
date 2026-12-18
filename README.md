# Real-Time Computer Vision & Pose Tracking Pipeline

A modular real-time video processing and pose analysis application built in Python using **OpenCV**, **MediaPipe Tasks (`PoseLandmarker`)**, **NumPy**, and **PySide6**. It captures live camera feeds, video files, or network streams on a background worker thread, applies preprocessing and Region-of-Interest (ROI) cropping, computes visibility-gated joint angles and exercise repetitions, and renders a dark-mode **Pose Studio** desktop interface.

---

## Project Structure

```text
pose-tracking-pipeline/
├── src/
│   └── pose_pipeline/
│       ├── __init__.py          # Package exports
│       ├── capture.py           # VideoCaptureStream with error handling & reconnect support
│       ├── preprocess.py        # Aspect-ratio resizing, ROI cropping, BGR/RGB/Grayscale helpers
│       ├── pose_detector.py     # MediaPipe PoseLandmarker wrapper, angle math & RepCounterState
│       ├── visualizer.py        # Skeleton drawing, ROI box & FPSTracker
│       ├── main.py              # Application entry point (launches Pose Studio)
│       ├── py.typed             # PEP 561 type-checking marker
│       └── ui/
│           ├── __init__.py
│           └── studio_window.py # PySide6 PoseStudioWindow & PipelineWorker QThread
├── tests/
│   └── test_pipeline_logic.py   # Pytest unit tests for angles, ROI, visibility & reps
├── pyproject.toml               # Package metadata, scripts & pytest configuration
├── pyrefly.toml                 # Pyrefly type-checker configuration
├── requirements.txt             # Core runtime dependencies
└── README.md
```

---

## Setup & Installation

### 1. Create and Activate a Virtual Environment (Windows PowerShell)

```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e . --no-build-isolation --no-deps
```

### 2. Download a MediaPipe Pose Landmarker Model

Place `pose_landmarker_lite.task` (or `pose_landmarker_full.task`) in the project root.

---

## Running the Application

Run `src/pose_pipeline/main.py` directly (e.g. via your IDE Play button or Python):

```powershell
python src/pose_pipeline/main.py
```

### Controls & Keyboard Shortcuts
- **Exercise Selector**: Switch between `squat` and `curl` rep counting.
- **Processing Width**: Switch between `384`, `480`, and `640` px.
- **Toggle ROI Box** (`G`): Show or hide the active Region-of-Interest overlay.
- **Reset Reps** (`R`): Reset the repetition counter and stage.
- **Quit** (`Q` / `Esc`): Stop the capture thread and close the window.

---

## Testing & Type Checking

```powershell
pytest
pyrefly check
```
