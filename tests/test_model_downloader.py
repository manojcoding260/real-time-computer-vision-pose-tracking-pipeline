"""Unit tests for atomic, SHA-256-verified MediaPipe model bootstrapping."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pose_pipeline.model_downloader import MODEL_SPECS, ModelSpec, compute_sha256, ensure_model, main


def _fake_spec(variant: str, payload: bytes) -> ModelSpec:
    return ModelSpec(
        variant=variant,
        filename=f"pose_landmarker_{variant}.task",
        url=f"https://example.invalid/{variant}.task",
        sha256=hashlib.sha256(payload).hexdigest(),
    )


class _FakeResponse(io.BytesIO):
    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def test_ensure_model_downloads_atomically_and_verifies_sha256(tmp_path: Path) -> None:
    payload = b"verified-model-bytes-123456"
    fake_specs = {"lite": _fake_spec("lite", payload)}

    with (
        patch.dict(MODEL_SPECS, fake_specs, clear=True),
        patch("pose_pipeline.model_downloader.urlopen", return_value=_FakeResponse(payload)) as mock_open,
    ):
        result = ensure_model("lite", dest_dir=tmp_path)

    assert result == tmp_path / "pose_landmarker_lite.task"
    assert result.read_bytes() == payload
    assert compute_sha256(result) == fake_specs["lite"].sha256
    assert not (tmp_path / "pose_landmarker_lite.task.part").exists()
    mock_open.assert_called_once()


def test_ensure_model_skips_when_already_verified(tmp_path: Path) -> None:
    payload = b"cached-model-content"
    fake_specs = {"lite": _fake_spec("lite", payload)}
    dest = tmp_path / "pose_landmarker_lite.task"
    dest.write_bytes(payload)

    with (
        patch.dict(MODEL_SPECS, fake_specs, clear=True),
        patch("pose_pipeline.model_downloader.urlopen") as mock_open,
    ):
        result = ensure_model("lite", dest_dir=tmp_path)

    assert result == dest
    mock_open.assert_not_called()


def test_ensure_model_rejects_bad_checksum_and_cleans_part_file(tmp_path: Path) -> None:
    good = b"expected-bytes"
    bad = b"corrupted-bytes"
    fake_specs = {"lite": _fake_spec("lite", good)}

    with (
        patch.dict(MODEL_SPECS, fake_specs, clear=True),
        patch("pose_pipeline.model_downloader.urlopen", return_value=_FakeResponse(bad)),
        pytest.raises(ValueError, match="SHA-256 mismatch"),
    ):
        ensure_model("lite", dest_dir=tmp_path)

    assert not (tmp_path / "pose_landmarker_lite.task").exists()
    assert not (tmp_path / "pose_landmarker_lite.task.part").exists()


def test_ensure_model_rejects_unknown_variant(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown model variant"):
        ensure_model("ultra", dest_dir=tmp_path)


def test_model_downloader_cli_all(tmp_path: Path) -> None:
    with patch("pose_pipeline.model_downloader.ensure_model") as mock_ensure:
        mock_ensure.side_effect = lambda v, dest_dir=None, force=False: (
            tmp_path / f"pose_landmarker_{v}.task"
        )
        rc = main(["--all", "--dest-dir", str(tmp_path)])

    assert rc == 0
    assert mock_ensure.call_count == 2


def test_model_downloader_cli_error_returns_nonzero(tmp_path: Path) -> None:
    mock_err = MagicMock(side_effect=ValueError("checksum failed"))
    with patch("pose_pipeline.model_downloader.ensure_model", mock_err):
        assert main(["--variant", "lite", "--dest-dir", str(tmp_path)]) == 1


def test_user_models_dir_and_config_auto_download(tmp_path: Path) -> None:
    from pose_pipeline.config import PipelineConfig, user_models_dir

    with patch.dict("os.environ", {"LOCALAPPDATA": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path)}):
        cache_dir = user_models_dir()
        assert cache_dir == tmp_path / "pose_pipeline" / "models"

        cfg = PipelineConfig(model="lite")
        with (
            patch("pose_pipeline.config.resolve_model_path", side_effect=FileNotFoundError("missing")),
            patch("pose_pipeline.model_downloader.ensure_model", return_value=cache_dir / "pose_landmarker_lite.task") as mock_ensure,
        ):
            resolved = cfg.resolved_model_path(auto_download=True)
            assert resolved == cache_dir / "pose_landmarker_lite.task"
            mock_ensure.assert_called_once_with("lite")
