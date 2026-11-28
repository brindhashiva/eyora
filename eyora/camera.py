"""
eyora.camera
============
Webcam capture module.

Handles camera initialisation, frame capture, mirroring, and release.
Designed to be used as a context manager or called manually.
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Raised when the camera cannot be opened or a frame cannot be read."""


class Camera:
    """
    Wraps an OpenCV VideoCapture device.

    Parameters
    ----------
    index : int
        Video device index (0 = first camera, 1 = second, etc.).
    width : int
        Requested capture width in pixels.
    height : int
        Requested capture height in pixels.
    fps : int
        Requested frame rate.
    mirror : bool
        If True, frames are flipped horizontally (selfie-view).
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Open the camera device.  Raises CameraError if it fails."""
        logger.info("Opening camera index=%d (%dx%d @ %d fps)", self.index, self.width, self.height, self.fps)
        cap = cv2.VideoCapture(self.index)

        if not cap.isOpened():
            raise CameraError(
                f"Could not open camera at index {self.index}. "
                "Check that a webcam is connected and not in use by another application."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        # Warm up: discard the first few frames which may be dark on some cameras
        for _ in range(3):
            cap.read()

        self._cap = cap
        logger.info("Camera opened successfully (actual size: %dx%d)",
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self) -> np.ndarray:
        """
        Capture and return one frame as a BGR numpy array.

        Returns
        -------
        np.ndarray
            BGR image of shape (height, width, 3).

        Raises
        ------
        CameraError
            If the camera is not open or a frame cannot be read.
        """
        if self._cap is None or not self._cap.isOpened():
            raise CameraError("Camera is not open. Call open() first.")

        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError(
                "Failed to read a frame from the camera. "
                "The device may have been disconnected."
            )

        if self.mirror:
            frame = cv2.flip(frame, 1)

        return frame

    def release(self) -> None:
        """Release the camera device and free resources."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Camera released.")

    @property
    def is_open(self) -> bool:
        """True if the camera is currently open."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def actual_width(self) -> int:
        """Actual capture width reported by the driver (may differ from requested)."""
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def actual_height(self) -> int:
        """Actual capture height reported by the driver."""
        if self._cap is None:
            return 0
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.release()
        return False  # do not suppress exceptions

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def list_available_cameras(max_index: int = 5) -> list[int]:
        """
        Probe camera indices 0 … max_index-1 and return those that open.

        Useful for letting the user choose their webcam when multiple
        devices are present.  OpenCV probe warnings are suppressed.
        """
        import os, sys

        available: list[int] = []
        # Suppress noisy OpenCV V4L2/FFMPEG probe warnings to stderr
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        old_stderr = os.dup(2)
        os.dup2(devnull_fd, 2)
        try:
            for idx in range(max_index):
                cap = cv2.VideoCapture(idx)
                if cap.isOpened():
                    available.append(idx)
                cap.release()
        finally:
            os.dup2(old_stderr, 2)
            os.close(old_stderr)
            os.close(devnull_fd)
        return available
