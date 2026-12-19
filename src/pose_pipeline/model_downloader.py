"""Atomic, SHA-256-verified downloader for official MediaPipe PoseLandmarker models."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import sys
from urllib.request import urlopen

from pose_pipeline.config import MODEL_PRESETS, user_models_dir

logger = logging.getLogger(__name__)

_CHUNK_SIZE = 65536


@dataclass(frozen=True)
class ModelSpec:
    """Download URL and expected SHA-256 digest for a MediaPipe `.task` bundle."""

    variant: str
    filename: str
    url: str
    sha256: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "lite": ModelSpec(
        variant="lite",
        filename=MODEL_PRESETS["lite"],
        url=(
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        ),
        sha256="59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    ),
    "full": ModelSpec(
        variant="full",
        filename=MODEL_PRESETS["full"],
        url=(
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
        ),
        sha256="4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad",
    ),
}


def compute_sha256(path: Path) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(
    variant: str = "lite",
    dest_dir: Path | None = None,
    *,
    force: bool = False,
    timeout_sec: float = 60.0,
) -> Path:
    """Ensure a verified MediaPipe `.task` model exists in `dest_dir`.

    Downloads atomically via a `.part` temp file, validates SHA-256 checksum,
    and renames into place only after verification succeeds.
    """
    key = variant.strip().lower()
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model variant {variant!r}; expected one of {tuple(MODEL_SPECS)}")

    spec = MODEL_SPECS[key]
    target_dir = dest_dir if dest_dir is not None else user_models_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    dest_path = target_dir / spec.filename

    if dest_path.is_file() and not force:
        actual = compute_sha256(dest_path)
        if actual == spec.sha256:
            logger.info("Model %r already verified at %s", key, dest_path)
            return dest_path
        logger.warning(
            "Existing model %s checksum mismatch (expected %s, got %s); re-downloading",
            dest_path,
            spec.sha256,
            actual,
        )

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    digest = hashlib.sha256()
    try:
        logger.info("Downloading %r model from %s", key, spec.url)
        with urlopen(spec.url, timeout=timeout_sec) as response, part_path.open("wb") as out:
            while chunk := response.read(_CHUNK_SIZE):
                out.write(chunk)
                digest.update(chunk)

        actual = digest.hexdigest()
        if actual != spec.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {spec.filename}: expected {spec.sha256}, got {actual}"
            )

        os.replace(part_path, dest_path)
        logger.info("Verified and saved %r model to %s", key, dest_path)
        return dest_path
    except Exception:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download and verify MediaPipe PoseLandmarker .task models."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--variant", choices=tuple(MODEL_SPECS.keys()), help="Single model variant.")
    group.add_argument("--all", action="store_true", help="Download all model variants.")
    parser.add_argument("--dest-dir", type=Path, default=None, help="Override destination dir.")
    parser.add_argument("--force", action="store_true", help="Re-download even if verified.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = _build_parser().parse_args(argv)
    variants = list(MODEL_SPECS.keys()) if args.all else [args.variant]
    try:
        for variant in variants:
            path = ensure_model(variant, dest_dir=args.dest_dir, force=args.force)
            print(f"[ok] {variant}: {path}")
    except Exception as exc:  # noqa: BLE001
        print(f"[error] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
