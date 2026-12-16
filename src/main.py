"""End-to-end real-time pose tracking pipeline entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

# Ensure project root is importable when launched directly via editor Play button
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import cv2

from src.capture import StreamCaptureError, VideoCaptureStream
from src.pose_detector import PoseDetector, RepCounterState
from src.preprocess import ROI, preprocess_frame
from src.visualizer import FPSTracker, render_frame

DEFAULT_ROI_STR = "0.15,0.05,0.85,0.95"
DEFAULT_RESOLUTION = "480p"
DEFAULT_MODEL = "pose_landmarker_lite.task"

AVAILABLE_RESOLUTIONS: dict[str, int] = {
    "480p": 480,
    "720p": 1280,
    "1080p": 1920,
}
AVAILABLE_MODELS: tuple[str, ...] = (
    "pose_landmarker_lite.task",
    "pose_landmarker_full.task",
)


def _select_exercise_angle(angles_deg: dict[str, float] | None, exercise: str) -> float | None:
    """Select and average visible bilateral joint angles for the active exercise."""
    if not angles_deg:
        return None

    keys = ("left_elbow", "right_elbow") if exercise == "curl" else ("left_knee", "right_knee")
    vals = [angles_deg[k] for k in keys if k in angles_deg]
    if not vals:
        return None
    return sum(vals) / len(vals)


def parse_source(raw_source: str) -> int | str:
    """Parse an integer webcam index or keep a file path / stream URL as str."""
    try:
        return int(raw_source)
    except ValueError:
        return raw_source


def parse_roi(raw_roi: str | None) -> ROI | None:
    """Parse 'x1,y1,x2,y2' normalized coordinates into an ROI object."""
    if raw_roi is None:
        return None
    parts = [p.strip() for p in raw_roi.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"ROI must be 'x1,y1,x2,y2' in [0.0, 1.0], got {raw_roi!r}"
        )
    try:
        x1, y1, x2, y2 = (float(val) for val in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"ROI coordinates must be numbers, got {raw_roi!r}"
        ) from exc

    try:
        return ROI(x1=x1, y1=y1, x2=x2, y2=y2)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_width(raw_width: str) -> int:
    """Parse resolution presets ('480p', '720p', '1080p') or a positive integer width."""
    cleaned = raw_width.strip().lower()
    if cleaned in AVAILABLE_RESOLUTIONS:
        return AVAILABLE_RESOLUTIONS[cleaned]
    try:
        width = int(cleaned)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Resolution must be 480p, 720p, 1080p, or a positive integer width, got {raw_width!r}"
        ) from exc
    if width <= 0:
        raise argparse.ArgumentTypeError(f"Width must be positive, got {width}")
    return width


def prompt_runtime_options(args: argparse.Namespace) -> None:
    """Interactively prompt for resolution and model when not explicitly passed via CLI."""
    print(f"available resolution : {','.join(AVAILABLE_RESOLUTIONS.keys())}")
    if args.width is None:
        while True:
            raw_res = input("resolution : ").strip()
            if not raw_res:
                args.width = AVAILABLE_RESOLUTIONS[DEFAULT_RESOLUTION]
                print(f"-> using default resolution: {DEFAULT_RESOLUTION}")
                break
            try:
                args.width = parse_width(raw_res)
                break
            except argparse.ArgumentTypeError as exc:
                print(f"Invalid resolution ({exc}). Please enter 480p, 720p, or 1080p.")
    else:
        print(f"resolution : {args.width}")

    print(f"available model : {','.join(AVAILABLE_MODELS)}")
    if args.model is None:
        while True:
            raw_model = input("model : ").strip()
            if not raw_model:
                args.model = DEFAULT_MODEL
                print(f"-> using default model: {DEFAULT_MODEL}")
                break
            # Allow typing shorthand ('lite' / 'full') or full filename
            if raw_model.lower() == "lite":
                args.model = "pose_landmarker_lite.task"
                break
            if raw_model.lower() == "full":
                args.model = "pose_landmarker_full.task"
                break
            args.model = raw_model
            break
    else:
        print(f"model : {args.model}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-Time Computer Vision & Pose Tracking Pipeline"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g., 0), video file path, or stream URL (default: 0).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to MediaPipe PoseLandmarker .task model file (prompts if omitted).",
    )
    parser.add_argument(
        "--width",
        type=parse_width,
        default=None,
        help="Target resolution ('480p', '720p', '1080p') or pixel width (prompts if omitted).",
    )
    parser.add_argument(
        "--target-fps",
        type=float,
        default=30.0,
        help="Target loop pacing FPS (default: 30.0; set <= 0 for uncapped).",
    )
    parser.add_argument(
        "--exercise",
        choices=("squat", "curl"),
        default="squat",
        help="Exercise tracked by RepCounterState (default: squat).",
    )
    parser.add_argument(
        "--roi",
        default=DEFAULT_ROI_STR,
        help=f"Normalized ROI 'x1,y1,x2,y2' (default: {DEFAULT_ROI_STR}).",
    )
    parser.add_argument(
        "--draw-roi",
        action="store_true",
        default=True,
        help="Draw the ROI bounding box on the output frame (default: True).",
    )
    parser.add_argument(
        "--no-draw-roi",
        action="store_false",
        dest="draw_roi",
        help="Disable drawing the ROI bounding box on the output frame.",
    )
    parser.add_argument(
        "--no-angles",
        action="store_true",
        help="Disable joint angle calculation and HUD angle readouts.",
    )
    parser.add_argument(
        "--reconnect",
        action="store_true",
        help="Attempt automatic reconnection on live camera/stream read failures.",
    )
    parser.add_argument(
        "--window-name",
        default="Pose Tracking Pipeline",
        help="OpenCV display window title.",
    )
    return parser


def run_pipeline(args: argparse.Namespace) -> int:
    prompt_runtime_options(args)

    source = parse_source(args.source)
    roi = parse_roi(args.roi)
    fps_tracker = FPSTracker(smoothing=0.15)
    rep_counter = RepCounterState(exercise=args.exercise)
    start_time = time.perf_counter()
    last_timestamp_ms = -1
    frame_period = (1.0 / args.target_fps) if args.target_fps and args.target_fps > 0 else 0.0

    # Create resizable window so minimize, maximize, and close ('X') buttons respond properly
    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(args.window_name, 960, 720)

    try:
        with (
            VideoCaptureStream(source=source, reconnect=args.reconnect) as stream,
            PoseDetector(
                model_path=args.model,
                compute_angles=not args.no_angles,
            ) as detector,
        ):
            for frame in stream.frames():
                iter_start = time.perf_counter()

                prep = preprocess_frame(
                    frame,
                    target_width=args.width,
                    roi=roi,
                )

                elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                if elapsed_ms <= last_timestamp_ms:
                    elapsed_ms = last_timestamp_ms + 1
                last_timestamp_ms = elapsed_ms

                detection = detector.detect(prep.rgb_frame, timestamp_ms=elapsed_ms)

                joint_angle = (
                    _select_exercise_angle(detection.angles_deg, args.exercise)
                    if detection.body_visible
                    else None
                )
                rep_info = rep_counter.update(joint_angle)

                if frame_period > 0.0:
                    work_elapsed = time.perf_counter() - iter_start
                    remaining = frame_period - work_elapsed
                    if remaining > 0.0:
                        time.sleep(remaining)

                fps = fps_tracker.tick()

                extra_lines = [
                    f"{str(rep_info['exercise']).title()} Reps: {rep_info['reps']} ({rep_info['stage']})",
                    "Keys: Q or ESC to quit",
                ]

                output = render_frame(
                    display_frame=prep.display_frame,
                    roi_frame=prep.roi_frame,
                    roi_offset=prep.roi_offset,
                    fps=fps,
                    status_text=detection.status_label,
                    pose_landmarks_list=detection.raw_landmarks if detection.detected else None,
                    angles_deg=detection.angles_deg if detection.body_visible else None,
                    draw_roi=args.draw_roi,
                    extra_lines=extra_lines,
                )

                cv2.imshow(args.window_name, output)

                key = cv2.waitKey(5) & 0xFF
                if key in (ord("q"), 27):
                    break
                if cv2.getWindowProperty(args.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

    except StreamCaptureError as exc:
        print(f"[main] Stream capture error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"[main] Model or resource not found: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[main] Interrupted by user.")
    finally:
        cv2.destroyAllWindows()

    return 0


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())