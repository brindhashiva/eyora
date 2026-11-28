"""
eyora.tracking.gaze
===================
Gaze vector estimation from MediaPipe iris and eye-corner landmarks.

Algorithm
---------
1. For each eye, compute the iris centre as the mean of the 5 iris landmark
   points (centre + 4 ring points).
2. Compute the eye-corner anchor: the vector from the inner to outer eye
   corner defines the natural horizontal axis of the eye.
3. Normalise the iris centre position within the eye bounding box to produce
   a (gaze_x, gaze_y) value in the range [0, 1] where:
     - (0, 0) = top-left of the eye bounding box (looking upper-left)
     - (1, 1) = bottom-right (looking lower-right)
     - (0.5, 0.5) = centre of the eye (neutral gaze)
4. Combine both eyes with a configurable weight (default: average) to produce
   the final gaze vector.

The gaze vector is in screen-independent normalised space.  Mapping to actual
screen coordinates happens in the control layer (see eyora/control/cursor.py)
after calibration offsets are applied.

Landmark indices used (MediaPipe 478-point model)
-------------------------------------------------
Right eye corners : 33 (outer), 133 (inner)
Left eye corners  : 362 (inner), 263 (outer)
Right iris        : 468–472  (468 = centre)
Left iris         : 473–477  (473 = centre)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from eyora.detection import DetectionResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Landmark indices
# ---------------------------------------------------------------------------

# Eye corner indices (inner/outer) for bounding box computation
RIGHT_EYE_OUTER  = 33
RIGHT_EYE_INNER  = 133
LEFT_EYE_INNER   = 362
LEFT_EYE_OUTER   = 263

# Vertical eye span landmarks (top/bottom for height normalisation)
RIGHT_EYE_TOP    = 159
RIGHT_EYE_BOTTOM = 145
LEFT_EYE_TOP     = 386
LEFT_EYE_BOTTOM  = 374

# Iris centre indices
RIGHT_IRIS_CENTER = 468
LEFT_IRIS_CENTER  = 473


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class GazeResult:
    """
    Normalised gaze vector for a single frame.

    Attributes
    ----------
    gaze_x : float
        Horizontal gaze position in [0, 1].  0 = looking left, 1 = right.
    gaze_y : float
        Vertical gaze position in [0, 1].  0 = looking up, 1 = down.
    right_gaze : tuple[float, float] | None
        Per-eye gaze for the right eye, or None if not detected.
    left_gaze : tuple[float, float] | None
        Per-eye gaze for the left eye, or None if not detected.
    confidence : float
        Confidence score 0–1.  Higher = both eyes contributing equally.
    valid : bool
        True if at least one eye produced a usable gaze estimate.
    """
    gaze_x: float = 0.5
    gaze_y: float = 0.5
    right_gaze: Optional[tuple[float, float]] = None
    left_gaze: Optional[tuple[float, float]] = None
    confidence: float = 0.0
    valid: bool = False


# ---------------------------------------------------------------------------
# Estimator
# ---------------------------------------------------------------------------

class GazeEstimator:
    """
    Estimates normalised gaze direction from DetectionResult landmarks.

    Parameters
    ----------
    eye_weight_right : float
        Weight given to the right eye (0–1).  Left weight = 1 - this.
        Default 0.5 means equal weighting.
    iris_margin : float
        Fractional margin added to the eye bounding box before normalising
        the iris position.  Prevents clipping at extreme gaze angles.
    """

    def __init__(
        self,
        eye_weight_right: float = 0.5,
        iris_margin: float = 0.1,
    ) -> None:
        self._weight_r = max(0.0, min(1.0, eye_weight_right))
        self._weight_l = 1.0 - self._weight_r
        self._margin = iris_margin

    def estimate(self, detection: DetectionResult) -> GazeResult:
        """
        Compute gaze from a DetectionResult.

        Parameters
        ----------
        detection : DetectionResult
            Output of FaceDetector.process() for the current frame.

        Returns
        -------
        GazeResult
            Populated gaze result.  If no face is detected, returns a
            default centred result with valid=False.
        """
        result = GazeResult()

        if not detection.detected or detection.landmarks is None:
            return result

        lm = detection.landmarks

        right_gaze = self._eye_gaze(
            lm,
            iris_centre_idx=RIGHT_IRIS_CENTER,
            inner_corner_idx=RIGHT_EYE_INNER,
            outer_corner_idx=RIGHT_EYE_OUTER,
            top_idx=RIGHT_EYE_TOP,
            bottom_idx=RIGHT_EYE_BOTTOM,
        )

        left_gaze = self._eye_gaze(
            lm,
            iris_centre_idx=LEFT_IRIS_CENTER,
            inner_corner_idx=LEFT_EYE_INNER,
            outer_corner_idx=LEFT_EYE_OUTER,
            top_idx=LEFT_EYE_TOP,
            bottom_idx=LEFT_EYE_BOTTOM,
        )

        result.right_gaze = right_gaze
        result.left_gaze = left_gaze

        # Combine eyes
        if right_gaze is not None and left_gaze is not None:
            result.gaze_x = self._weight_r * right_gaze[0] + self._weight_l * left_gaze[0]
            result.gaze_y = self._weight_r * right_gaze[1] + self._weight_l * left_gaze[1]
            result.confidence = 1.0
            result.valid = True
        elif right_gaze is not None:
            result.gaze_x, result.gaze_y = right_gaze
            result.confidence = 0.6
            result.valid = True
        elif left_gaze is not None:
            result.gaze_x, result.gaze_y = left_gaze
            result.confidence = 0.6
            result.valid = True

        return result

    def _eye_gaze(
        self,
        lm: list,
        iris_centre_idx: int,
        inner_corner_idx: int,
        outer_corner_idx: int,
        top_idx: int,
        bottom_idx: int,
    ) -> Optional[tuple[float, float]]:
        """
        Compute normalised gaze (gx, gy) for one eye.

        Returns None if any required landmark is out of range.
        """
        max_idx = len(lm) - 1
        required = [iris_centre_idx, inner_corner_idx, outer_corner_idx,
                    top_idx, bottom_idx]
        if any(i > max_idx for i in required):
            return None

        # Iris centre in normalised image coords (0-1)
        ix = lm[iris_centre_idx].x
        iy = lm[iris_centre_idx].y

        # Eye bounding box from corner and top/bottom landmarks
        x_coords = [lm[inner_corner_idx].x, lm[outer_corner_idx].x]
        y_coords = [lm[top_idx].y, lm[bottom_idx].y]

        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Apply margin so the iris hitting the edge doesn't clip to 0/1
        x_span = max(x_max - x_min, 1e-6)
        y_span = max(y_max - y_min, 1e-6)
        x_min -= x_span * self._margin
        x_max += x_span * self._margin
        y_min -= y_span * self._margin
        y_max += y_span * self._margin

        x_span = max(x_max - x_min, 1e-6)
        y_span = max(y_max - y_min, 1e-6)

        gx = np.clip((ix - x_min) / x_span, 0.0, 1.0)
        gy = np.clip((iy - y_min) / y_span, 0.0, 1.0)

        return float(gx), float(gy)
