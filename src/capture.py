"""Video capture and stream error handling for the pose tracking pipeline."""

from __future__ import annotations

from collections.abc import Iterator
import time

import cv2
import numpy as np


class StreamCaptureError(RuntimeError):
    """Raised when a camera or video stream cannot be opened or fails repeatedly."""


class VideoCaptureStream:
    """Manages video capture from a webcam index, video file, or network stream."""

    def __init__(
        self,
        source: int | str = 0,
        max_consecutive_failures: int = 15,
        retry_delay_sec: float = 0.03,
        reconnect: bool = False,
        max_reconnects: int = 3,
        width: int | None = 640,
        height: int | None = 480,
    ) -> None:
        self.source = source
        self.max_consecutive_failures = max(1, max_consecutive_failures)
        self.retry_delay_sec = max(0.0, retry_delay_sec)
        self.reconnect = reconnect
        self.max_reconnects = max(0, max_reconnects)
        self.width = width
        self.height = height

        self._cap: cv2.VideoCapture | None = None
        self._consecutive_failures = 0
        self._reconnect_count = 0

    def open(self) -> None:
        """Open the video source and apply capture resolution hints."""
        self.release()

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            raise StreamCaptureError(f"Unable to open video source: {self.source!r}")

        # Minimize internal camera buffer lag for live streams
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        if self.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))

        self._cap = cap
        self._consecutive_failures = 0

    def read(self) -> np.ndarray | None:
        """Read a single valid frame; returns None if stream ends or retries are exhausted."""
        if self._cap is None or not self._cap.isOpened():
            self.open()

        assert self._cap is not None

        while True:
            try:
                ok, frame = self._cap.read()
            except cv2.error as exc:
                self._handle_read_failure(f"OpenCV read error: {exc}")
                if self._should_stop():
                    return None
                continue

            if ok and frame is not None and frame.size > 0:
                self._consecutive_failures = 0
                return frame

            self._handle_read_failure("Empty or unreadable frame received.")
            if self._should_stop():
                return None

    def _handle_read_failure(self, reason: str) -> None:
        self._consecutive_failures += 1
        if self._consecutive_failures == 1 or self._consecutive_failures % 5 == 0:
            print(
                f"[capture] Warning ({self._consecutive_failures}/"
                f"{self.max_consecutive_failures}): {reason}"
            )
        if self.retry_delay_sec > 0:
            time.sleep(self.retry_delay_sec)

    def _should_stop(self) -> bool:
        if self._consecutive_failures < self.max_consecutive_failures:
            return False

        if isinstance(self.source, str) and not self._is_network_stream(self.source):
            return True

        if self.reconnect and self._reconnect_count < self.max_reconnects:
            self._reconnect_count += 1
            print(
                f"[capture] Attempting reconnect "
                f"({self._reconnect_count}/{self.max_reconnects})..."
            )
            try:
                self.open()
                return False
            except StreamCaptureError as exc:
                print(f"[capture] Reconnect failed: {exc}")

        return True

    @staticmethod
    def _is_network_stream(source: str) -> bool:
        lowered = source.lower()
        return lowered.startswith(
            ("rtsp://", "rtsps://", "http://", "https://", "udp://", "rtmp://")
        )

    def frames(self) -> Iterator[np.ndarray]:
        """Yield valid frames until stream ends, fails, or is closed."""
        self.open()
        try:
            while self._cap is not None and self._cap.isOpened():
                frame = self.read()
                if frame is None:
                    break
                yield frame
        finally:
            self.release()

    def release(self) -> None:
        """Release the underlying OpenCV capture device safely."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    def __enter__(self) -> VideoCaptureStream:
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()