"""
eyora.detection
===============
Face and eye landmark detection using MediaPipe FaceLandmarker (Tasks API).

This module wraps MediaPipe's FaceLandmarker for use in a continuous webcam
loop.  It operates in VIDEO running-mode so that tracking smoothness is
maintained across frames without requiring the async callback of LIVE_STREAM.

Key outputs per frame
---------------------
- detected        : bool — whether a face was found
- landmarks       : list[NormalizedLandmark] | None — 478 landmarks (468 mesh
                    + 10 iris)
- left_iris       : list[NormalizedLandmark] | None — indices 474-477
- right_iris      : list[NormalizedLandmark] | None — indices 468-471
- left_eye_pts    : list[NormalizedLandmark] | None — 16-point left eye contour
- right_eye_pts   : list[NormalizedLandmark] | None — 16-point right eye contour
- blendshapes     : list[Category] | None — 52 facial blendshapes (incl. blink)

Iris landmark indices (MediaPipe FaceMesh 478-point model)
  Right iris centre : 468
  Right iris ring   : 469, 470, 471, 472  (but connection set uses 468-471)
  Left iris centre  : 473
  Left iris ring    : 474, 475, 476, 477
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants — MediaPipe 478-point landmark indices
# ---------------------------------------------------------------------------

# Iris rings (the 4 outer points; centre is [0])
RIGHT_IRIS_INDICES = [468, 469, 470, 471, 472]
LEFT_IRIS_INDICES  = [473, 474, 475, 476, 477]

# Eye contour index sets (from FACE_LANDMARKS_LEFT/RIGHT_EYE connections)
# These are used for EAR (eye aspect ratio) blink detection in Phase 2.
RIGHT_EYE_UPPER = [246, 161, 160, 159, 158, 157]
RIGHT_EYE_LOWER = [33,  7,  163, 144, 145, 153]
LEFT_EYE_UPPER  = [466, 388, 387, 386, 385, 384]
LEFT_EYE_LOWER  = [263, 249, 390, 373, 374, 380]

# Default model path (resolved relative to this file's package root)
_DEFAULT_MODEL = Path(__file__).parent.parent / "assets" / "models" / "face_landmarker.task"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    """All face/eye data extracted from a single frame."""

    detected: bool = False
    landmarks: Optional[list] = None          # all 478 NormalizedLandmarks
    left_iris: Optional[list] = None          # 5 iris points
    right_iris: Optional[list] = None         # 5 iris points
    left_eye_contour: Optional[list] = None   # 16-point left eye ring
    right_eye_contour: Optional[list] = None  # 16-point right eye ring
    blendshapes: Optional[list] = None        # 52 Category objects
    face_count: int = 0

    # Convenience: gaze-ready iris centres (normalised 0-1 coords)
    left_iris_center: Optional[tuple[float, float]] = None
    right_iris_center: Optional[tuple[float, float]] = None


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class FaceDetector:
    """
    Wraps MediaPipe FaceLandmarker for continuous video processing.

    Parameters
    ----------
    model_path : str | Path | None
        Path to the .task model bundle.  Defaults to
        ``assets/models/face_landmarker.task`` relative to the project root.
    detection_confidence : float
        Minimum confidence for face detection (0–1).
    tracking_confidence : float
        Minimum tracking confidence across frames (0–1).
    num_faces : int
        Maximum number of faces to detect (keep 1 for eye-mouse use).
    output_blendshapes : bool
        Whether to compute 52 facial blendshapes (needed for blink scores).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        detection_confidence: float = 0.7,
        tracking_confidence: float = 0.7,
        num_faces: int = 1,
        output_blendshapes: bool = True,
    ) -> None:
        self._model_path = Path(model_path) if model_path else _DEFAULT_MODEL
        self._detection_conf = detection_confidence
        self._tracking_conf = tracking_confidence
        self._num_faces = num_faces
        self._output_blendshapes = output_blendshapes

        self._landmarker: Optional[mp_vision.FaceLandmarker] = None
        self._frame_index: int = 0        # monotonic frame counter for VIDEO mode
        self._start_time_ms: int = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Load the model and initialise the landmarker.  Call before process()."""
        if not self._model_path.exists():
            raise FileNotFoundError(
                f"Face landmarker model not found at: {self._model_path}\n"
                "Run:  python scripts/download_models.py  to fetch it."
            )

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self._model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=self._num_faces,
            min_face_detection_confidence=self._detection_conf,
            min_face_presence_confidence=self._detection_conf,
            min_tracking_confidence=self._tracking_conf,
            output_face_blendshapes=self._output_blendshapes,
            output_facial_transformation_matrixes=False,
        )
        # Suppress verbose mediapipe init logs (INFO/WARNING level)
        os.environ.setdefault("GLOG_minloglevel", "3")

        self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        self._start_time_ms = int(time.monotonic() * 1000)
        self._frame_index = 0
        logger.info("FaceDetector ready (model: %s)", self._model_path.name)

    def close(self) -> None:
        """Release the landmarker and free model resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None
            logger.info("FaceDetector closed.")

    @property
    def is_open(self) -> bool:
        return self._landmarker is not None

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def process(self, frame_bgr: np.ndarray) -> DetectionResult:
        """
        Run face landmark detection on one BGR frame.

        Parameters
        ----------
        frame_bgr : np.ndarray
            A BGR uint8 image from OpenCV (e.g., from Camera.read()).

        Returns
        -------
        DetectionResult
            Populated result object.  If no face is found, ``detected`` is
            False and all landmark fields are None.

        Raises
        ------
        RuntimeError
            If open() has not been called.
        """
        if self._landmarker is None:
            raise RuntimeError("FaceDetector is not open. Call open() first.")

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode requires a monotonically increasing timestamp in ms
        timestamp_ms = int(time.monotonic() * 1000) - self._start_time_ms
        self._frame_index += 1

        raw = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        return self._parse_result(raw)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_result(raw) -> DetectionResult:
        """Convert a raw FaceLandmarkerResult into our DetectionResult."""
        result = DetectionResult()
        result.face_count = len(raw.face_landmarks)

        if result.face_count == 0:
            return result

        result.detected = True
        lm = raw.face_landmarks[0]  # first (and usually only) face
        result.landmarks = lm

        # Blendshapes (available only when output_face_blendshapes=True)
        if raw.face_blendshapes:
            result.blendshapes = raw.face_blendshapes[0]

        # --- Iris landmarks ---
        result.right_iris = [lm[i] for i in RIGHT_IRIS_INDICES if i < len(lm)]
        result.left_iris  = [lm[i] for i in LEFT_IRIS_INDICES  if i < len(lm)]

        # Iris centres (average of the ring points, normalised 0-1)
        if result.right_iris:
            result.right_iris_center = (
                float(np.mean([p.x for p in result.right_iris])),
                float(np.mean([p.y for p in result.right_iris])),
            )
        if result.left_iris:
            result.left_iris_center = (
                float(np.mean([p.x for p in result.left_iris])),
                float(np.mean([p.y for p in result.left_iris])),
            )

        # --- Eye contour landmarks ---
        all_indices = RIGHT_EYE_UPPER + RIGHT_EYE_LOWER
        result.right_eye_contour = [lm[i] for i in all_indices if i < len(lm)]

        all_indices = LEFT_EYE_UPPER + LEFT_EYE_LOWER
        result.left_eye_contour = [lm[i] for i in all_indices if i < len(lm)]

        return result

    # ------------------------------------------------------------------
    # Context-manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "FaceDetector":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------

def draw_face_landmarks(
    frame_bgr: np.ndarray,
    result: DetectionResult,
    draw_mesh: bool = False,
    draw_contours: bool = True,
    draw_irises: bool = True,
    mesh_color: tuple[int, int, int] = (80, 80, 80),
    contour_color: tuple[int, int, int] = (0, 220, 0),
    iris_color: tuple[int, int, int] = (0, 180, 255),
) -> np.ndarray:
    """
    Draw face landmarks onto a BGR frame (in-place) and return it.

    Parameters
    ----------
    frame_bgr : np.ndarray
        The image to draw on.
    result : DetectionResult
        Detection output from FaceDetector.process().
    draw_mesh : bool
        Draw the full 468-point tessellation (heavy; off by default).
    draw_contours : bool
        Draw eye/face contours (clean, recommended).
    draw_irises : bool
        Draw iris circles.
    """
    if not result.detected or result.landmarks is None:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    lm = result.landmarks

    def to_px(pt) -> tuple[int, int]:
        return (int(pt.x * w), int(pt.y * h))

    # --- Full mesh tessellation (optional, expensive) ---
    if draw_mesh:
        for conn in FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION:
            p1 = to_px(lm[conn.start])
            p2 = to_px(lm[conn.end])
            cv2.line(frame_bgr, p1, p2, mesh_color, 1, cv2.LINE_AA)

    # --- Contours: eyes, brows, lips, face oval ---
    if draw_contours:
        for conn in FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS:
            if conn.start < len(lm) and conn.end < len(lm):
                p1 = to_px(lm[conn.start])
                p2 = to_px(lm[conn.end])
                cv2.line(frame_bgr, p1, p2, contour_color, 1, cv2.LINE_AA)

    # --- Iris circles ---
    if draw_irises:
        for iris_pts in (result.left_iris, result.right_iris):
            if iris_pts and len(iris_pts) >= 4:
                centre = to_px(iris_pts[0])
                # Radius ≈ distance from centre to any ring point
                edge = to_px(iris_pts[1])
                radius = max(2, int(np.hypot(
                    centre[0] - edge[0], centre[1] - edge[1]
                )))
                cv2.circle(frame_bgr, centre, radius, iris_color, 1, cv2.LINE_AA)
                cv2.circle(frame_bgr, centre, 2, iris_color, -1, cv2.LINE_AA)

    return frame_bgr


def draw_status_overlay(
    frame_bgr: np.ndarray,
    result: DetectionResult,
    fps: float = 0.0,
    tracking_enabled: bool = True,
) -> np.ndarray:
    """
    Draw a minimal HUD onto the frame:
      • FPS counter (top-left)
      • Face detected / No face indicator (top-right)
      • Tracking enabled/disabled badge (bottom-left)

    Returns the frame with the overlay drawn in-place.
    """
    h, w = frame_bgr.shape[:2]
    font      = cv2.FONT_HERSHEY_SIMPLEX
    small     = 0.5
    medium    = 0.65
    thickness = 1

    # Semi-transparent dark banner at top
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 32), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.55, frame_bgr, 0.45, 0, frame_bgr)

    # FPS — top left
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(frame_bgr, fps_text, (8, 22), font, medium,
                (200, 200, 200), thickness, cv2.LINE_AA)

    # Face status — top right
    if result.detected:
        status_text  = "Face: DETECTED"
        status_color = (60, 220, 60)
    else:
        status_text  = "Face: NOT FOUND"
        status_color = (60, 60, 220)

    (tw, _), _ = cv2.getTextSize(status_text, font, medium, thickness)
    cv2.putText(frame_bgr, status_text, (w - tw - 8, 22), font, medium,
                status_color, thickness, cv2.LINE_AA)

    # Tracking badge — bottom left
    if tracking_enabled:
        badge_text  = "TRACKING: ON"
        badge_color = (60, 220, 60)
    else:
        badge_text  = "TRACKING: OFF"
        badge_color = (60, 60, 220)

    cv2.rectangle(frame_bgr, (0, h - 28), (160, h), (20, 20, 20), -1)
    cv2.putText(frame_bgr, badge_text, (8, h - 10), font, small,
                badge_color, thickness, cv2.LINE_AA)

    # Iris centre coordinates (bottom right, when detected)
    if result.detected and result.left_iris_center and result.right_iris_center:
        lx, ly = result.left_iris_center
        rx, ry = result.right_iris_center
        iris_info = f"L({lx:.2f},{ly:.2f}) R({rx:.2f},{ry:.2f})"
        (tw2, _), _ = cv2.getTextSize(iris_info, font, 0.4, 1)
        cv2.rectangle(frame_bgr, (w - tw2 - 10, h - 28), (w, h), (20, 20, 20), -1)
        cv2.putText(frame_bgr, iris_info, (w - tw2 - 6, h - 10), font, 0.4,
                    (180, 180, 60), 1, cv2.LINE_AA)

    return frame_bgr
