"""Video capture, stream health monitoring, and recovery for the pose tracking pipeline."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import logging
import re
import threading
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_NETWORK_STREAM_PREFIXES: tuple[str, ...] = (
    "rtsp://",
    "rtsps://",
    "http://",
    "https://",
    "udp://",
    "rtmp://",
)
_CREDENTIAL_FALLBACK_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.\-]*://)[^/@]+@")


def _sanitize_source(source: int | str) -> int | str:
    """Redact embedded `user:pass@` credentials from network stream URLs for safe logging/errors."""
    if not isinstance(source, str):
        return source
    if not source.lower().startswith(_NETWORK_STREAM_PREFIXES):
        return source

    try:
        parts = urlsplit(source)
        if parts.username is None and parts.password is None:
            return source
        host = parts.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"***@{host}"
        if parts.port is not None:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except ValueError:
        return _CREDENTIAL_FALLBACK_RE.sub(r"\1***@", source)


class StreamCaptureError(RuntimeError):
    """Raised when a video source cannot be opened or fails repeatedly."""


@dataclass(frozen=True)
class CameraDevice:
    """Represents a discovered video capture device."""

    index: int
    name: str


def discover_cameras(
    *,
    max_probe: int = 4,
    probe_opencv: bool = False,
    qt_devices: Sequence[Any] | None = None,
) -> list[CameraDevice]:
    """Discover available camera devices using QtMultimedia or optional OpenCV probing."""
    devices: list[CameraDevice] = []
    if qt_devices is None:
        try:
            from PySide6.QtMultimedia import QMediaDevices

            qt_devices = list(QMediaDevices.videoInputs())
        except Exception as exc:  # noqa: BLE001
            logger.debug("QtMultimedia camera enumeration unavailable: %s", exc)
            qt_devices = []

    for idx, dev in enumerate(qt_devices):
        desc = dev.description() if hasattr(dev, "description") else str(dev)
        label = desc.strip() if isinstance(desc, str) and desc.strip() else f"Camera {idx}"
        devices.append(CameraDevice(index=idx, name=label))

    if devices or not probe_opencv:
        return devices

    for idx in range(max(0, max_probe)):
        cap = cv2.VideoCapture(idx)
        try:
            if cap.isOpened():
                devices.append(CameraDevice(index=idx, name=f"Camera {idx}"))
        finally:
            cap.release()

    return devices


class VideoCaptureStream:
    """Manages video capture across webcams, video files, and network streams.

    Supports low-latency buffer configuration, consecutive failure tracking,
    optional reconnection for live sources, and context-manager cleanup.
    """

    def __init__(
        self,
        source: int | str = 0,
        *,
        max_consecutive_failures: int = 15,
        retry_delay_sec: float = 0.03,
        reconnect: bool = False,
        max_reconnects: int = 3,
        width: int | None = 640,
        height: int | None = 480,
        stop_event: threading.Event | None = None,
        loop: bool = False,
        open_timeout_ms: int = 5000,
        read_timeout_ms: int = 5000,
    ) -> None:
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be at least 1.")
        if retry_delay_sec < 0.0:
            raise ValueError("retry_delay_sec cannot be negative.")
        if max_reconnects < 0:
            raise ValueError("max_reconnects cannot be negative.")
        if open_timeout_ms < 0:
            raise ValueError("open_timeout_ms cannot be negative.")
        if read_timeout_ms < 0:
            raise ValueError("read_timeout_ms cannot be negative.")

        self.source = source
        self.max_consecutive_failures = max_consecutive_failures
        self.retry_delay_sec = retry_delay_sec
        self.reconnect = reconnect
        self.max_reconnects = max_reconnects
        self.width = width
        self.height = height
        self._stop_event = stop_event
        self.loop = loop
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms

        self._cap: cv2.VideoCapture | None = None
        self._consecutive_failures = 0
        self._reconnect_count = 0

    @property
    def is_open(self) -> bool:
        """Return True if the underlying capture device is currently open."""
        return self._cap is not None and self._cap.isOpened()

    def open(self) -> None:
        """Open the video source and apply capture properties."""
        self.release()

        is_network = isinstance(self.source, str) and self._is_network_stream(self.source)
        open_prop = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
        read_prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        used_params = False

        if is_network and open_prop is not None and read_prop is not None:
            params = [
                open_prop,
                self.open_timeout_ms,
                read_prop,
                self.read_timeout_ms,
            ]
            try:
                cap = cv2.VideoCapture(self.source, cv2.CAP_ANY, params)
                used_params = True
            except TypeError:
                cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source)

        if not cap.isOpened():
            cap.release()
            safe_source = _sanitize_source(self.source)
            raise StreamCaptureError(f"Unable to open video source: {safe_source!r}")

        if is_network and not used_params:
            if open_prop is not None:
                cap.set(open_prop, float(self.open_timeout_ms))
            if read_prop is not None:
                cap.set(read_prop, float(self.read_timeout_ms))

        # Keep internal camera buffering minimal to favor fresh frames over stale ones
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        if self.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))

        self._cap = cap
        self._consecutive_failures = 0

    def read(self) -> np.ndarray | None:
        """Read and return a valid BGR frame, or None on end-of-stream or exhaustion."""
        if self._stop_requested():
            return None
        if not self.is_open:
            self.open()

        assert self._cap is not None

        while not self._stop_requested():
            try:
                ok, frame = self._cap.read()
            except cv2.error as exc:
                self._record_failure(f"OpenCV read error: {exc}")
                if self._should_stop():
                    return None
                continue

            if ok and frame is not None and frame.size > 0:
                self._consecutive_failures = 0
                self._reconnect_count = 0
                return frame

            # Local video files end immediately at EOF (or rewind once if loop=True)
            if self._is_local_file():
                if self.loop and not self._stop_requested():
                    try:
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
                        ok_rewind, rewound_frame = self._cap.read()
                        if ok_rewind and rewound_frame is not None and rewound_frame.size > 0:
                            self._consecutive_failures = 0
                            self._reconnect_count = 0
                            return rewound_frame
                    except cv2.error as exc:
                        logger.warning(
                            "Failed to loop video %r: %s", _sanitize_source(self.source), exc
                        )
                return None

            self._record_failure("Empty or unreadable frame received.")
            if self._should_stop():
                return None

        return None

    def frames(self) -> Iterator[np.ndarray]:
        """Yield valid BGR frames until stream termination, unrecovered error, or close."""
        if not self.is_open:
            self.open()
        try:
            while self.is_open and not self._stop_requested():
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

    def _stop_requested(self) -> bool:
        return self._stop_event is not None and self._stop_event.is_set()

    def _is_local_file(self) -> bool:
        return isinstance(self.source, str) and not self._is_network_stream(self.source)

    def _record_failure(self, reason: str) -> None:
        """Increment failure counter, log periodic warnings, and back off briefly."""
        self._consecutive_failures += 1
        if self._consecutive_failures == 1 or self._consecutive_failures % 5 == 0:
            logger.warning(
                "Capture read issue (%d/%d) for source %r: %s",
                self._consecutive_failures,
                self.max_consecutive_failures,
                _sanitize_source(self.source),
                reason,
            )
        if self.retry_delay_sec > 0.0 and not self._stop_requested():
            if self._stop_event is not None:
                self._stop_event.wait(self.retry_delay_sec)
            else:
                time.sleep(self.retry_delay_sec)

    def _should_stop(self) -> bool:
        """Determine whether to stop reading or attempt a stream reconnect."""
        if self._stop_requested():
            return True

        if self._consecutive_failures < self.max_consecutive_failures:
            return False

        # Local video files naturally stop at end-of-file rather than reconnecting
        if self._is_local_file():
            return True

        if self.reconnect and self._reconnect_count < self.max_reconnects:
            self._reconnect_count += 1
            logger.info(
                "Attempting stream reconnect (%d/%d) for source %r...",
                self._reconnect_count,
                self.max_reconnects,
                _sanitize_source(self.source),
            )
            try:
                self.open()
                return False
            except StreamCaptureError as exc:
                logger.error(
                    "Reconnect failed for source %r: %s", _sanitize_source(self.source), exc
                )

        return True

    @staticmethod
    def _is_network_stream(source: str) -> bool:
        """Return True if `source` uses a recognized network streaming scheme."""
        return source.lower().startswith(_NETWORK_STREAM_PREFIXES)

    def __enter__(self) -> VideoCaptureStream:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release()