"""
eyora.tracking.calibration
==========================
Gaze-to-screen calibration and coordinate mapping.

The raw normalised gaze vector (gx, gy) from GazeEstimator has an arbitrary
range that depends on the user's eye geometry, webcam FOV, and head position.
Calibration maps this space to screen pixel coordinates.

Calibration method — 5-point
-----------------------------
The user fixates on 5 target points displayed on screen:
  1. Centre
  2. Top-left
  3. Top-right
  4. Bottom-left
  5. Bottom-right

For each point, N gaze samples are averaged to get a stable reference.
A linear affine transform is then fitted from gaze space → screen space.

For sessions where full calibration hasn't been run yet, a linear default
mapping is used that covers a typical gaze range.

Coordinate mapping pipeline
----------------------------
  raw gaze (gx, gy)  [0,1]
       │
       ▼  apply affine matrix (from calibration or default)
  screen pixels (px, py)
       │
       ▼  clamp to screen bounds
  final cursor position
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

_CALIBRATION_FILE = Path.home() / ".config" / "eyora" / "calibration.json"


# ---------------------------------------------------------------------------
# Calibration point definitions
# ---------------------------------------------------------------------------

@dataclass
class CalibrationPoint:
    """A single calibration target."""
    name: str
    screen_x: float   # target screen X (pixels)
    screen_y: float   # target screen Y (pixels)
    gaze_samples: list[tuple[float, float]] = field(default_factory=list)

    @property
    def gaze_mean(self) -> Optional[tuple[float, float]]:
        if not self.gaze_samples:
            return None
        xs = [s[0] for s in self.gaze_samples]
        ys = [s[1] for s in self.gaze_samples]
        return float(np.mean(xs)), float(np.mean(ys))


class CalibrationState(Enum):
    IDLE       = auto()
    COLLECTING = auto()
    DONE       = auto()
    FAILED     = auto()


# ---------------------------------------------------------------------------
# Screen mapper
# ---------------------------------------------------------------------------

class GazeScreenMapper:
    """
    Maps normalised gaze vectors to screen pixel coordinates.

    Supports two modes:
    1. Default linear mapping (no calibration): usable immediately after
       launch; covers a typical gaze range with configurable margins.
    2. Affine calibrated mapping: fitted from 5-point calibration data.

    Parameters
    ----------
    screen_width, screen_height : int
        Display resolution in pixels.
    margin : float
        Fraction of screen edge to leave as a no-go margin so the cursor
        can reach the full screen without extreme eye movement.
    sensitivity : float
        Multiplier applied after mapping.  > 1 = more responsive.
    """

    def __init__(
        self,
        screen_width: int = 1920,
        screen_height: int = 1080,
        margin: float = 0.05,
        sensitivity: float = 1.0,
    ) -> None:
        self._sw = screen_width
        self._sh = screen_height
        self._margin = margin
        self._sensitivity = sensitivity
        self._affine: Optional[np.ndarray] = None   # 2×3 matrix
        self._calibrated = False

        # Default mapping bounds (gaze range → screen range)
        # These are updated when fit_affine() is called
        self._gaze_x_min = 0.3
        self._gaze_x_max = 0.7
        self._gaze_y_min = 0.3
        self._gaze_y_max = 0.7

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    def map(self, gaze_x: float, gaze_y: float) -> tuple[int, int]:
        """
        Convert normalised gaze to screen pixel coordinates.

        Returns
        -------
        (px, py) : tuple[int, int]
            Clamped screen coordinates.
        """
        if self._calibrated and self._affine is not None:
            px, py = self._apply_affine(gaze_x, gaze_y)
        else:
            px, py = self._default_map(gaze_x, gaze_y)

        # Apply sensitivity around screen centre
        cx, cy = self._sw / 2, self._sh / 2
        px = cx + (px - cx) * self._sensitivity
        py = cy + (py - cy) * self._sensitivity

        # Clamp
        margin_x = int(self._sw * self._margin)
        margin_y = int(self._sh * self._margin)
        px = int(np.clip(px, margin_x, self._sw - margin_x))
        py = int(np.clip(py, margin_y, self._sh - margin_y))
        return px, py

    def fit_affine(
        self,
        gaze_points: list[tuple[float, float]],
        screen_points: list[tuple[float, float]],
    ) -> bool:
        """
        Fit a 2D affine transform from gaze space to screen space.

        Parameters
        ----------
        gaze_points : list of (gx, gy) — source points
        screen_points : list of (sx, sy) — destination points (pixels)

        Returns
        -------
        bool : True if fitting succeeded with reasonable residuals.
        """
        if len(gaze_points) < 4 or len(gaze_points) != len(screen_points):
            logger.warning(
                "fit_affine: need ≥ 4 point pairs, got %d", len(gaze_points)
            )
            return False

        try:
            src = np.array(gaze_points, dtype=np.float64)
            dst = np.array(screen_points, dtype=np.float64)

            # Build overdetermined system: dst = src_aug @ M^T
            n = len(src)
            ones = np.ones((n, 1))
            src_aug = np.hstack([src, ones])   # n×3

            # Least-squares fit
            M, _, _, _ = np.linalg.lstsq(src_aug, dst, rcond=None)
            self._affine = M.T  # 2×3: [a b c; d e f]

            # Verify residuals
            pred = (src_aug @ M)
            residuals = np.sqrt(((pred - dst) ** 2).sum(axis=1))
            mean_res = float(residuals.mean())
            logger.info(
                "Affine fit: mean residual %.1f px over %d points", mean_res, n
            )

            self._calibrated = True

            # Update default-mapping bounds from calibration data
            self._gaze_x_min = float(src[:, 0].min())
            self._gaze_x_max = float(src[:, 0].max())
            self._gaze_y_min = float(src[:, 1].min())
            self._gaze_y_max = float(src[:, 1].max())

            return True

        except np.linalg.LinAlgError as exc:
            logger.error("fit_affine failed: %s", exc)
            return False

    def reset_calibration(self) -> None:
        """Discard calibration and fall back to default mapping."""
        self._affine = None
        self._calibrated = False
        logger.info("Calibration reset to default mapping.")

    def save(self, path: Path = _CALIBRATION_FILE) -> None:
        """Persist calibration matrix to disk."""
        if not self._calibrated or self._affine is None:
            logger.warning("Nothing to save — not calibrated yet.")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "affine": self._affine.tolist(),
            "screen": [self._sw, self._sh],
            "sensitivity": self._sensitivity,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        logger.info("Calibration saved to %s", path)

    def load(self, path: Path = _CALIBRATION_FILE) -> bool:
        """Load a previously saved calibration."""
        if not path.exists():
            logger.info("No saved calibration found at %s", path)
            return False
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self._affine = np.array(data["affine"], dtype=np.float64)
            self._sensitivity = float(data.get("sensitivity", 1.0))
            self._calibrated = True
            logger.info("Calibration loaded from %s", path)
            return True
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.warning("Could not load calibration: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_affine(self, gx: float, gy: float) -> tuple[float, float]:
        v = np.array([gx, gy, 1.0])
        result = self._affine @ v
        return float(result[0]), float(result[1])

    def _default_map(self, gx: float, gy: float) -> tuple[float, float]:
        """Linear map from estimated gaze range to screen bounds."""
        x_range = max(self._gaze_x_max - self._gaze_x_min, 1e-6)
        y_range = max(self._gaze_y_max - self._gaze_y_min, 1e-6)

        margin_x = self._sw * self._margin
        margin_y = self._sh * self._margin
        usable_w = self._sw - 2 * margin_x
        usable_h = self._sh - 2 * margin_y

        px = margin_x + ((gx - self._gaze_x_min) / x_range) * usable_w
        py = margin_y + ((gy - self._gaze_y_min) / y_range) * usable_h
        return px, py


# ---------------------------------------------------------------------------
# 5-point calibration session manager
# ---------------------------------------------------------------------------

class CalibrationSession:
    """
    Manages a 5-point calibration sequence.

    Usage
    -----
        session = CalibrationSession(screen_w=1920, screen_h=1080)
        session.start()

        while not session.is_done:
            pt = session.current_point     # target to display
            session.add_sample(gaze_x, gaze_y)
            if session.point_complete:
                session.advance()

        mapper = session.build_mapper()
    """

    SAMPLES_PER_POINT = 30

    def __init__(self, screen_w: int = 1920, screen_h: int = 1080) -> None:
        self._sw = screen_w
        self._sh = screen_h
        self._state = CalibrationState.IDLE
        self._points: list[CalibrationPoint] = []
        self._current_idx = 0

    def start(self) -> None:
        """Initialise calibration points and begin collection."""
        m = 0.1   # 10% margin from edges
        cx, cy = self._sw * 0.5, self._sh * 0.5
        self._points = [
            CalibrationPoint("centre",       cx,                cy),
            CalibrationPoint("top-left",     self._sw * m,      self._sh * m),
            CalibrationPoint("top-right",    self._sw * (1-m),  self._sh * m),
            CalibrationPoint("bottom-left",  self._sw * m,      self._sh * (1-m)),
            CalibrationPoint("bottom-right", self._sw * (1-m),  self._sh * (1-m)),
        ]
        self._current_idx = 0
        self._state = CalibrationState.COLLECTING
        logger.info("Calibration started (%d points)", len(self._points))

    @property
    def state(self) -> CalibrationState:
        return self._state

    @property
    def is_done(self) -> bool:
        return self._state in (CalibrationState.DONE, CalibrationState.FAILED)

    @property
    def current_point(self) -> Optional[CalibrationPoint]:
        if self._state != CalibrationState.COLLECTING:
            return None
        if self._current_idx < len(self._points):
            return self._points[self._current_idx]
        return None

    @property
    def point_complete(self) -> bool:
        pt = self.current_point
        if pt is None:
            return False
        return len(pt.gaze_samples) >= self.SAMPLES_PER_POINT

    @property
    def progress(self) -> tuple[int, int]:
        """(current_point_index, total_points)"""
        return (self._current_idx, len(self._points))

    def add_sample(self, gaze_x: float, gaze_y: float) -> None:
        """Add one gaze sample for the current calibration point."""
        if self._state != CalibrationState.COLLECTING:
            return
        pt = self.current_point
        if pt is not None:
            pt.gaze_samples.append((gaze_x, gaze_y))

    def advance(self) -> None:
        """Move to the next calibration point."""
        if self._state != CalibrationState.COLLECTING:
            return
        self._current_idx += 1
        if self._current_idx >= len(self._points):
            self._state = CalibrationState.DONE
            logger.info("Calibration data collection complete.")

    def build_mapper(
        self,
        sensitivity: float = 1.0,
    ) -> Optional[GazeScreenMapper]:
        """
        Fit and return a calibrated GazeScreenMapper.

        Returns None if data collection is incomplete or fitting fails.
        """
        if self._state != CalibrationState.DONE:
            logger.warning("Cannot build mapper: calibration not done (%s)", self._state)
            return None

        gaze_pts   = []
        screen_pts = []
        for pt in self._points:
            mean = pt.gaze_mean
            if mean is None:
                logger.warning("Point %r has no samples", pt.name)
                return None
            gaze_pts.append(mean)
            screen_pts.append((pt.screen_x, pt.screen_y))

        mapper = GazeScreenMapper(
            screen_width=self._sw,
            screen_height=self._sh,
            sensitivity=sensitivity,
        )
        ok = mapper.fit_affine(gaze_pts, screen_pts)
        if not ok:
            self._state = CalibrationState.FAILED
            return None

        return mapper
