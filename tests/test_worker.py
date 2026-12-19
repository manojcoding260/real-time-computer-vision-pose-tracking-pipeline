"""Unit tests for ui/worker.py: clamped ROI compositing and unilateral curl tracking."""

from __future__ import annotations

import numpy as np

from pose_pipeline.pose_detector import RepCounterState
from pose_pipeline.ui.worker import PipelineWorker, paste_roi_clamped


def test_paste_roi_clamped_handles_all_edge_overhangs() -> None:
    # Top-left negative offset
    output = np.zeros((20, 20, 3), dtype=np.uint8)
    annotated = np.full((10, 10, 3), 7, dtype=np.uint8)
    paste_roi_clamped(output, annotated, (-4, -3))
    assert output[:7, :6].sum() == 7 * 7 * 6 * 3
    assert output[7:, :].sum() == 0

    # Bottom-right overflow
    output2 = np.zeros((20, 20, 3), dtype=np.uint8)
    paste_roi_clamped(output2, annotated, (15, 16))
    assert output2[16:, 15:].sum() == 4 * 5 * 3 * 7
    assert output2[:16, :].sum() == 0

    # Completely offscreen (no exception, no mutation)
    output3 = np.zeros((20, 20, 3), dtype=np.uint8)
    paste_roi_clamped(output3, annotated, (25, 25))
    paste_roi_clamped(output3, annotated, (-15, -15))
    assert output3.sum() == 0


def test_unilateral_curl_occlusion_produces_zero_phantom_reps() -> None:
    left = RepCounterState(exercise="curl")
    right = RepCounterState(exercise="curl")

    # Flex left arm down (<55 deg) while right arm stays extended (170 deg)
    for _ in range(2):
        reps, stage, _ = PipelineWorker._update_exercise_counters(
            "curl", {"left_elbow": 45.0, "right_elbow": 170.0}, left, right
        )
    assert reps == 0
    assert stage == "DOWN"

    # Left arm suddenly occluded -> only right_elbow (170 deg) visible;
    # independent tracking must NOT trigger a phantom rep
    for _ in range(3):
        reps, stage, _ = PipelineWorker._update_exercise_counters(
            "curl", {"right_elbow": 170.0}, left, right
        )
    assert reps == 0
    assert stage == "DOWN"  # left remains in DOWN until it returns & extends


def test_simultaneous_held_left_and_active_right_curl_counts_reps() -> None:
    left = RepCounterState(exercise="curl")
    right = RepCounterState(exercise="curl")

    # Left arm held curled at 45 deg, right arm curls 45 -> 170
    for _ in range(2):
        PipelineWorker._update_exercise_counters(
            "curl", {"left_elbow": 45.0, "right_elbow": 45.0}, left, right
        )
    for _ in range(2):
        reps, stage, _ = PipelineWorker._update_exercise_counters(
            "curl", {"left_elbow": 45.0, "right_elbow": 170.0}, left, right
        )

    assert reps == 1
    assert stage == "DOWN"
