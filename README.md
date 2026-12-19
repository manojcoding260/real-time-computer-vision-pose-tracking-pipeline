# Pose Studio — Real-Time Computer Vision & Pose Tracking Pipeline

[![CI](https://github.com/manojcoding260/real-time-computer-vision-pose-tracking-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/manojcoding260/real-time-computer-vision-pose-tracking-pipeline/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A modular real-time computer vision and pose-tracking desktop application built in Python with **OpenCV**, **MediaPipe Tasks (`PoseLandmarker`)**, **NumPy**, and **PySide6**.

Pose Studio captures live camera feeds or local video files on a background `QThread`, applies aspect-ratio resizing and interactive Region-of-Interest (ROI) cropping, computes aspect-ratio-corrected 2D joint angles and exercise repetitions (`squat`, `curl`), plays non-blocking SFX + optional offline TTS cues, and persists user preferences via `QSettings`.

---

## Key Features

- **Thread-Safe Pipeline Execution**: Immutable `PipelineConfig` snapshots with lock-synchronized runtime parameter updates (`exercise`, `target_width`, `ROI`, `draw_roi`, `reset_reps`), exception-safe `_ui_busy` frame backpressure, `QImage.copy()` memory ownership, and interruptible `Pause` / `Resume` / `Stop` teardown.
- **Live Camera ↔ Video Switching & Loop Mode**: Enumerates cameras via `PySide6.QtMultimedia.QMediaDevices` (with `Refresh`), opens local `.mp4`/`.avi`/`.mov`/`.mkv`/`.webm` files with immediate EOF handling and optional **Loop Video**, and cleanly switches sources via **Use Camera** / **Open Video**.
- **Network Stream Hardening**: Redacts `user:pass@` credentials in logs/errors via `_sanitize_source()` and enforces open/read timeouts for network streams.
- **Interactive ROI Editor**: Adjust normalized `L / T / R / B` bounds (`0.00–1.00`) in real time with inverted-region protection and clamped ROI compositing.
- **Visibility-Gated Exercise Analytics**: Aspect-ratio-corrected 2D joint angles, decoupled `body_visible` detection, declarative `EXERCISE_SPECS`, bilateral squat averaging, and alternating bicep-curl peak detection (`min` elbow angle with `55°/155°` thresholds).
- **Non-Blocking Audio Assistant**: Dedicated daemon thread + bounded drop-oldest queue with pure in-memory WAV themes (`Minimal`, `Arcade`, `Gym`), master volume (`0–100%`), optional offline `pyttsx3` TTS (with Windows COM lifecycle safety), framing guidance (`> 2s`), depth coaching, countdowns, and session summaries.
- **Verified Model Bootstrapper**: Atomic `.part` download and SHA-256 checksum verification for official MediaPipe `lite` and `full` `.task` bundles.
- **Structured Rotating Logs**: Timestamped diagnostics written to `~/.pose_studio/logs/pose_studio.log` (2 MB × 3 backups) alongside console output.

---

## Project Structure

```text
pose-tracking-pipeline/
├── .github/workflows/
│   └── ci.yml                   # GitHub Actions CI (pytest + pyrefly)
├── src/
│   └── pose_pipeline/
│       ├── __init__.py          # Package exports
│       ├── config.py            # Immutable PipelineConfig & model path resolution
│       ├── model_downloader.py  # Atomic SHA-256-verified .task model bootstrapper
│       ├── logging_config.py    # Rotating file + console logging setup
│       ├── capture.py           # VideoCaptureStream, URL redaction, timeouts & camera discovery
│       ├── preprocess.py        # Aspect-ratio resizing, ROI cropping & color conversions
│       ├── pose_detector.py     # MediaPipe PoseLandmarker wrapper, angle math & RepCounterState
│       ├── visualizer.py        # Skeleton drawing, ROI box & FPSTracker
│       ├── audio_assistant.py   # Backwards-compatible re-export shim for pose_pipeline.audio
│       ├── audio/
│       │   ├── __init__.py
│       │   ├── sfx.py           # In-memory WAV tone synthesis & sound themes
│       │   ├── tts.py           # Optional pyttsx3 speaker & Windows COM helpers
│       │   └── assistant.py     # AudioAssistant worker thread, queue & coaching triggers
│       ├── ui/
│       │   ├── __init__.py
│       │   ├── styles.py        # Design tokens, QSS stylesheets & cross-platform font helpers
│       │   ├── widgets.py       # GlassCard & reusable control factories
│       │   ├── worker.py        # PipelineWorker QThread, EXERCISE_SPECS & clamped ROI paste
│       │   └── studio_window.py # PoseStudioWindow layout, QSettings & signal wiring
│       ├── main.py              # Application bootstrap (CLI flags, logging & launches UI)
│       ├── py.typed             # PEP 561 type-checking marker
│       └── resources/
│           └── models/          # Local cache for .task models (gitignored)
├── tests/                       # Pytest unit, UI, audio, downloader & CV integration tests
├── LICENSE                      # MIT License
├── pyproject.toml               # Authoritative package metadata, deps & pytest config
├── pyrefly.toml                 # Pyrefly type-checker configuration
├── requirements.txt             # Runtime deps (synced with pyproject.toml)
└── README.md
```

---

## Setup & Installation

`pyproject.toml` is the authoritative dependency manifest.

### 1. Create Environment & Install (Windows PowerShell + `uv`)

```powershell
uv venv .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]" --no-build-isolation --no-deps
```

Optional offline spoken TTS:

```powershell
uv pip install pyttsx3
```

### 2. Download Verified MediaPipe Models

`*.task` binaries are excluded from Git via `.gitignore`. Download and verify both models with:

```powershell
python -m pose_pipeline.model_downloader --all
```

Or download only the lightweight model:

```powershell
python -m pose_pipeline.model_downloader --variant lite
```

---

## Running Pose Studio

Launch directly from Python or your IDE Play button:

```powershell
python src/pose_pipeline/main.py
```

Optional startup flags:

```powershell
python -m pose_pipeline.main --mute --no-voice --no-sfx --volume 75
```

### Controls & Keyboard Shortcuts

| Control / Shortcut | Action |
|---|---|
| **Input Source / Refresh** | Select a discovered camera or re-scan devices |
| **Use Camera** (`C`) | Switch cleanly back to live camera |
| **Open Video** | Open a local video file (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`) |
| **Loop Video** | Replay local video files continuously at EOF |
| **Pose Model** | Switch between `lite` and `full` MediaPipe models |
| **Exercise / Width** | Switch between `squat` / `curl` and `384`–`1280` px width |
| **ROI Bounds / Reset ROI** | Adjust normalized `L / T / R / B` crop boundaries |
| **Pause / Resume / Stop** | Pause, resume, or stop the background capture thread |
| **`G`** (`Toggle ROI`) | Show or hide the active ROI overlay |
| **`R`** (`Reset Reps`) | Reset the repetition counter (with session summary if reps > 0) |
| **`M`** (`Mute` / `Unmute`) | Toggle all audio cues |
| **`V`** (`Voice + SFX` / `SFX Only`) | Toggle offline TTS announcements |
| **Theme / Volume** | Switch between `Minimal`, `Arcade`, `Gym` and adjust volume (`0–100%`) |
| **`Q`** / **`Esc`** | Save settings, stop worker & audio threads cleanly, and exit |

---

## Testing & Type Checking

```powershell
python -m pytest -v
pyrefly check
```

---

## License

Released under the [MIT License](LICENSE).
