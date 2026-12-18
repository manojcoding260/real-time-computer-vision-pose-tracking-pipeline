"""Unit tests for centralized PipelineConfig and model path resolution."""

import pytest

from pose_pipeline.config import PipelineConfig, resolve_model_path


def test_resolve_model_path_presets() -> None:
    lite = resolve_model_path("lite")
    full = resolve_model_path("full")
    assert lite.is_file()
    assert full.is_file()
    assert lite.name == "pose_landmarker_lite.task"
    assert full.name == "pose_landmarker_full.task"


def test_resolve_model_path_invalid_raises() -> None:
    with pytest.raises(ValueError):
        resolve_model_path("   ")
    with pytest.raises(FileNotFoundError):
        resolve_model_path("nonexistent_model.task")


def test_pipeline_config_validation() -> None:
    cfg = PipelineConfig(source=0, model="lite", target_width=480, exercise="squat")
    assert cfg.resolved_model_path().is_file()

    with pytest.raises(ValueError):
        PipelineConfig(source=-1)
    with pytest.raises(ValueError):
        PipelineConfig(source="   ")
    with pytest.raises(ValueError):
        PipelineConfig(target_width=0)
    with pytest.raises(ValueError):
        PipelineConfig(exercise="bench_press")
    with pytest.raises(ValueError):
        PipelineConfig(min_detection_confidence=1.5)
