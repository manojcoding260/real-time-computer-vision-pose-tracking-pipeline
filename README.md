# Pose Studio — Real-Time Computer Vision & Pose Tracking Pipeline

A modular real-time computer vision and pose-tracking desktop application built in Python with **OpenCV**, **MediaPipe Tasks (`PoseLandmarker`)**, **NumPy**, and **PySide6**.

Pose Studio captures live camera feeds or local video files on a background `QThread`, applies aspect-ratio resizing and interactive Region-of-Interest (ROI) cropping, computes visibility-gated joint angles and exercise repetitions (`squat`, `curl`), and renders a dark-mode desktop interface with persistent `QSettings`.

---

## Key Features

- **Thread-Safe Pipeline Execution**: Immutable `PipelineConfig` snapshots with lock-synchronized runtime parameter updates (`exercise`, `target_width`, `ROI`, `draw_roi`, `reset_reps`), `_ui_busy` frame backpressure, and interruptible `Pause` / `Resume` / `Stop` controls.
- **Camera Discovery & Video File Support**: Enumerates available cameras via `PySide6.QtMultimedia.QMediaDevices` (with `Refresh`), or opens local `.mp4`, `.avi`, `.mov`, `.mkv`, and `.webm` files with immediate EOF handling.
- **Interactive ROI Editor**: Adjust normalized Left/Top/Right/Bottom bounds (`0.00–1.00`) in real time with inverted-region protection and `Reset ROI`.
- **Visibility-Gated Exercise Analytics**: Computes aspect-ratio-corrected 2D joint angles (`left_elbow`, `right_elbow`, `left_knee`, `right_knee`) and hysteresis-debounced rep counts via `RepCounterState` (supporting alternating bicep curls and squats).
- **Persistent Preferences**: Automatically saves and restores source, model (`lite` / `full`), exercise, width, ROI bounds, and ROI visibility via `QSettings`.
- **Structured Rotating Logs**: Writes timestamped diagnostics to `~/.pose_studio/logs/pose_studio.log` (2 MB × 3 backups) alongside console output.

---

## Project Structure

```text
pose-tracking-pipeline/
├── src/
│   └── pose_pipeline/
│       ├── __init__.py          # Package exports
│       ├── config.py            # Immutable PipelineConfig & CWD-independent model resolution
│       ├── logging_config.py    # Rotating file + console logging setup
│       ├── capture.py           # VideoCaptureStream & camera device discovery
│       ├── preprocess.py        # Aspect-ratio resizing, ROI cropping, BGR/RGB/Grayscale helpers
│       ├── pose_detector.py     # MediaPipe PoseLandmarker wrapper, angle math & RepCounterState
│       ├── visualizer.py        # Skeleton drawing, ROI box & FPSTracker
│       ├── main.py              # Application bootstrap (logging + launches Pose Studio)
│       ├── py.typed             # PEP 561 type-checking marker
│       ├── resources/
│       │   └── models/          # Bundled MediaPipe .task models (lite & full)
│       └── ui/
│           ├── __init__.py
│           └── studio_window.py # PySide6 PoseStudioWindow & thread-safe PipelineWorker
├── tests/
│   ├── test_capture.py          # Capture stream & camera discovery tests
│   ├── test_config.py           # PipelineConfig & model path resolution tests
│   ├── test_integration_cv.py   # Real OpenCV VideoWriter + MediaPipe PoseLandmarker integration test
│   ├── test_logging.py          # Rotating file logging tests
│   ├── test_pipeline_logic.py   # Angle math, ROI & RepCounterState unit tests
│   ├── test_pose_detector.py    # PoseDetector unit tests
│   ├── test_studio_window.py    # PySide6 UI, QSettings & worker concurrency tests
│   └── test_visualizer.py       # FPSTracker & drawing helper tests
├── pyproject.toml               # Authoritative package metadata, dependencies & pytest config
├── pyrefly.toml                 # Pyrefly type-checker configuration
├── requirements.txt             # Runtime dependencies (synced with pyproject.toml)
└── README.md
```

---

## Setup & Installation

`pyproject.toml` is the authoritative dependency manifest.

### Windows (PowerShell + `uv`)

```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]" --no-build-isolation --no-deps
```

---

## Running Pose Studio

Run `src/pose_pipeline/main.py` directly (e.g. via your IDE Play button or Python):

```powershell
python src/pose_pipeline/main.py
```

### Controls & Keyboard Shortcuts

| Control / Shortcut | Action |
|---|---|
| **Input Source / Refresh** | Select a discovered camera or re-scan devices |
| **Video...** | Open a local video file (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) |
| **Pose Model** | Switch between `lite` and `full` MediaPipe models |
| **Exercise / Width** | Switch between `squat` / `curl` and `384`–`1280` px width |
| **ROI Bounds / Reset ROI** | Adjust normalized `L / T / R / B` crop boundaries |
| **Pause / Resume / Stop** | Pause, resume, or stop the background capture thread |
| **`G`** (`Toggle ROI`) | Show or hide the active ROI overlay |
| **`R`** (`Reset Reps`) | Reset the repetition counter and stage |
| **`Q`** / **`Esc`** | Save settings, stop worker thread cleanly, and exit |

---

### Model Assets

`*.task` binaries are excluded from Git via `.gitignore`. Place `pose_landmarker_lite.task` (and optionally `pose_landmarker_full.task`) in `src/pose_pipeline/resources/models/` before running.

---

## Testing & Type Checking

```powershell
python -m pytest -v
pyrefly check
```
