"""Centralized, validated configuration and resource resolution for Pose Studio."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from pose_pipeline.preprocess import ROI

MODELS_DIR: Path = Path(__file__).resolve().parent / "resources" / "models"

MODEL_PRESETS: dict[str, str] = {
    "lite": "pose_landmarker_lite.task",
    "full": "pose_landmarker_full.task",
}

DEFAULT_ROI: ROI = ROI(0.15, 0.05, 0.85, 0.95)
SUPPORTED_EXERCISES: tuple[str, ...] = ("squat", "curl")
SUPPORTED_WIDTHS: tuple[int, ...] = (384, 480, 640, 960, 1280)


def resolve_model_path(model: str) -> Path:
    """Resolve a model preset ('lite', 'full') or path to an existing .task file.

    Resolution order:
    1. Preset name in `MODEL_PRESETS` -> `MODELS_DIR / <preset_filename>`
    2. Explicit path as given (if it exists)
    3. Filename inside `MODELS_DIR` (if it exists)
    """
    cleaned = model.strip()
    if not cleaned:
        raise ValueError("Model name or path cannot be empty.")

    lower = cleaned.lower()
    if lower in MODEL_PRESETS:
        candidate = MODELS_DIR / MODEL_PRESETS[lower]
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Bundled '{lower}' model not found at {candidate}")

    explicit = Path(cleaned)
    if explicit.is_file():
        return explicit

    bundled = MODELS_DIR / cleaned
    if bundled.is_file():
        return bundled

    raise FileNotFoundError(f"PoseLandmarker model file not found: {model!r}")


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable, validated runtime configuration for the pose tracking pipeline."""

    source: int | str = 0
    model: str = "lite"
    target_width: int = 480
    exercise: str = "squat"
    roi: ROI = DEFAULT_ROI
    draw_roi: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    reconnect: bool = True
    loop_video: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.source, int):
            if self.source < 0:
                raise ValueError(f"Camera index must be >= 0, got {self.source}")
        elif isinstance(self.source, str):
            if not self.source.strip():
                raise ValueError("Video source string cannot be empty.")
        else:
            raise TypeError(f"source must be int or str, got {type(self.source).__name__}")

        if self.target_width <= 0:
            raise ValueError(f"target_width must be positive, got {self.target_width}")

        if self.exercise not in SUPPORTED_EXERCISES:
            raise ValueError(
                f"Unsupported exercise {self.exercise!r}; expected one of {SUPPORTED_EXERCISES}"
            )

        for name, val in (
            ("min_detection_confidence", self.min_detection_confidence),
            ("min_tracking_confidence", self.min_tracking_confidence),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")

    def with_updates(self, **changes: object) -> PipelineConfig:
        """Return a new validated `PipelineConfig` with specified fields replaced."""
        return replace(self, **changes)  # type: ignore[arg-type]

    def resolved_model_path(self) -> Path:
        """Return the validated filesystem path to the configured MediaPipe model."""
        return resolve_model_path(self.model)
