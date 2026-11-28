"""
eyora.tracking.blink
====================
Blink detection using a dual-channel state machine.

Two independent signals are fused for robust blink detection:

Channel 1 — Eye Aspect Ratio (EAR)
    EAR = (‖p2-p6‖ + ‖p3-p5‖) / (2 × ‖p1-p4‖)
    where p1–p6 are the six standardised eye contour points.
    EAR ≈ 0.3 when open, → 0 when fully closed.

Channel 2 — MediaPipe blendshape blink score
    eyeBlinkLeft / eyeBlinkRight category scores from the FaceLandmarker
    output.  Range 0–1; > 0.5 typically indicates a closed eye.

Both channels must agree before a blink is registered (AND logic).
This dual-channel approach significantly reduces false positives from:
  - Partial occlusion (glasses frames, hair)
  - Extreme head tilt
  - Poor lighting changing EAR geometry

State machine
-------------
  OPEN → CLOSING (threshold crossed for ≥ min_frames)
       → CLOSED  (sustained closure beyond min_frames)
       → OPEN    (threshold no longer crossed → blink confirmed)

A blink is emitted on the CLOSED → OPEN transition, ensuring the user
intended a full open-close-open cycle.

Involuntary blinks vs intentional blinks
-----------------------------------------
Fast blinks (< fast_blink_ms) are classified as involuntary and ignored
by default.  Slow sustained closures (> long_blink_ms) are classified as
intentional and can trigger a different action (e.g., pause tracking).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import numpy as np

from eyora.detection import DetectionResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EAR landmark indices (6-point eye model)
# ---------------------------------------------------------------------------
# Standard 6-point layout: p1=outer, p2=upper-outer, p3=upper-inner,
# p4=inner, p5=lower-inner, p6=lower-outer

RIGHT_EAR_PTS = [33, 160, 158, 133, 153, 144]   # outer,top1,top2,inner,bot1,bot2
LEFT_EAR_PTS  = [263, 387, 385, 362, 380, 373]


# Blendshape category names (MediaPipe face_landmarker blendshapes)
BLINK_RIGHT_SHAPE = "eyeBlinkRight"
BLINK_LEFT_SHAPE  = "eyeBlinkLeft"


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

class BlinkState(Enum):
    OPEN    = auto()
    CLOSING = auto()
    CLOSED  = auto()


@dataclass
class BlinkEvent:
    """
    Emitted once per detected blink.

    Attributes
    ----------
    eye : str
        "left", "right", or "both".
    duration_ms : float
        Duration of eye closure in milliseconds.
    intentional : bool
        True if duration exceeded the intentional-blink threshold.
    """
    eye: str
    duration_ms: float
    intentional: bool


@dataclass
class BlinkResult:
    """Per-frame blink detection output."""

    left_ear:  float = 0.0
    right_ear: float = 0.0
    left_blink_score:  float = 0.0
    right_blink_score: float = 0.0

    # True while the eye is currently closed
    left_closed:  bool = False
    right_closed: bool = False

    # Emitted at most once per frame; None if no blink completed this frame
    blink_event: Optional[BlinkEvent] = None


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class BlinkDetector:
    """
    Detects intentional eye blinks for use as click triggers.

    Parameters
    ----------
    ear_threshold : float
        EAR below this value = eye closed.  Default 0.22.
        Adjust lower for users with small eyes or who wear glasses.
    blink_score_threshold : float
        Blendshape blink score above this value = eye closed.  Default 0.5.
    min_frames : int
        Minimum consecutive frames the eye must be closed for a blink to
        register (anti-jitter).  Default 2 frames at 30 fps ≈ 67 ms.
    fast_blink_ms : float
        Blinks shorter than this (ms) are treated as involuntary.
        Default 40 ms.
    long_blink_ms : float
        Blinks longer than this (ms) are treated as intentional / deliberate.
        Default 150 ms.
    use_ear : bool
        Enable EAR channel.  Default True.
    use_blendshape : bool
        Enable blendshape channel.  Default True.
    require_both_channels : bool
        If True (default), both EAR AND blendshape must agree.
        If False, either channel is sufficient.
    """

    def __init__(
        self,
        ear_threshold: float = 0.22,
        blink_score_threshold: float = 0.5,
        min_frames: int = 2,
        fast_blink_ms: float = 40.0,
        long_blink_ms: float = 150.0,
        use_ear: bool = True,
        use_blendshape: bool = True,
        require_both_channels: bool = True,
    ) -> None:
        self._ear_thresh     = ear_threshold
        self._score_thresh   = blink_score_threshold
        self._min_frames     = min_frames
        self._fast_ms        = fast_blink_ms
        self._long_ms        = long_blink_ms
        self._use_ear        = use_ear
        self._use_bs         = use_blendshape
        self._require_both   = require_both_channels

        # Per-eye state
        self._state_l  = BlinkState.OPEN
        self._state_r  = BlinkState.OPEN
        self._frames_l = 0
        self._frames_r = 0
        self._close_time_l: Optional[float] = None
        self._close_time_r: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(self, detection: DetectionResult) -> BlinkResult:
        """
        Run blink detection on one frame's detection result.

        Parameters
        ----------
        detection : DetectionResult
            Output of FaceDetector.process() for the current frame.

        Returns
        -------
        BlinkResult
            Per-frame blink metrics and any completed blink event.
        """
        result = BlinkResult()

        if not detection.detected or detection.landmarks is None:
            self._reset_states()
            return result

        lm = detection.landmarks

        # --- EAR ---
        result.right_ear = self._compute_ear(lm, RIGHT_EAR_PTS)
        result.left_ear  = self._compute_ear(lm, LEFT_EAR_PTS)

        # --- Blendshape scores ---
        if detection.blendshapes:
            for cat in detection.blendshapes:
                name = cat.category_name
                if name == BLINK_RIGHT_SHAPE:
                    result.right_blink_score = float(cat.score)
                elif name == BLINK_LEFT_SHAPE:
                    result.left_blink_score  = float(cat.score)

        # --- Per-eye closed decision ---
        result.left_closed  = self._is_closed(result.left_ear,  result.left_blink_score)
        result.right_closed = self._is_closed(result.right_ear, result.right_blink_score)

        # --- State machine for each eye ---
        now = time.monotonic()
        left_event  = self._update_state("left",  result.left_closed,  now)
        right_event = self._update_state("right", result.right_closed, now)

        # Emit one event per frame; prefer "both" if both eyes blinked
        if left_event and right_event:
            result.blink_event = BlinkEvent(
                eye="both",
                duration_ms=max(left_event.duration_ms, right_event.duration_ms),
                intentional=left_event.intentional or right_event.intentional,
            )
        elif left_event:
            result.blink_event = left_event
        elif right_event:
            result.blink_event = right_event

        return result

    def reset(self) -> None:
        """Reset all state (call when face is lost and re-acquired)."""
        self._reset_states()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_ear(lm: list, indices: list[int]) -> float:
        """
        Eye Aspect Ratio from 6 landmark indices.
        Returns 0.0 if any index is out of range.
        """
        if any(i >= len(lm) for i in indices):
            return 0.0
        p = [(lm[i].x, lm[i].y) for i in indices]

        def dist(a, b):
            return np.hypot(a[0] - b[0], a[1] - b[1])

        vertical   = dist(p[1], p[5]) + dist(p[2], p[4])
        horizontal = dist(p[0], p[3])
        return float(vertical / (2.0 * max(horizontal, 1e-6)))

    def _is_closed(self, ear: float, score: float) -> bool:
        """Decide if an eye is closed using the configured channels."""
        ear_closed   = (ear < self._ear_thresh)   if self._use_ear else None
        score_closed = (score > self._score_thresh) if self._use_bs  else None

        if ear_closed is None and score_closed is None:
            return False
        if ear_closed is None:
            return bool(score_closed)
        if score_closed is None:
            return bool(ear_closed)

        if self._require_both:
            return ear_closed and score_closed
        return ear_closed or score_closed

    def _update_state(
        self,
        eye: str,
        closed: bool,
        now: float,
    ) -> Optional[BlinkEvent]:
        """
        Advance the state machine for one eye.
        Returns a BlinkEvent on the CLOSED→OPEN transition, else None.
        """
        if eye == "left":
            state   = self._state_l
            frames  = self._frames_l
            close_t = self._close_time_l
        else:
            state   = self._state_r
            frames  = self._frames_r
            close_t = self._close_time_r

        event: Optional[BlinkEvent] = None

        if closed:
            if state == BlinkState.OPEN:
                state   = BlinkState.CLOSING
                frames  = 1
                close_t = now
            elif state == BlinkState.CLOSING:
                frames += 1
                if frames >= self._min_frames:
                    state = BlinkState.CLOSED
            # Already CLOSED: just count frames
        else:
            if state == BlinkState.CLOSED:
                # Eye just re-opened → blink complete
                dur_ms = (now - close_t) * 1000.0 if close_t else 0.0
                if dur_ms >= self._fast_ms:
                    intentional = dur_ms >= self._long_ms
                    event = BlinkEvent(eye=eye, duration_ms=dur_ms,
                                       intentional=intentional)
                    logger.debug(
                        "Blink [%s]: %.1f ms  intentional=%s",
                        eye, dur_ms, intentional
                    )
                state   = BlinkState.OPEN
                frames  = 0
                close_t = None
            elif state == BlinkState.CLOSING:
                # Didn't hold long enough → reset
                state   = BlinkState.OPEN
                frames  = 0
                close_t = None

        # Write back
        if eye == "left":
            self._state_l  = state
            self._frames_l = frames
            self._close_time_l = close_t
        else:
            self._state_r  = state
            self._frames_r = frames
            self._close_time_r = close_t

        return event

    def _reset_states(self) -> None:
        self._state_l  = BlinkState.OPEN
        self._state_r  = BlinkState.OPEN
        self._frames_l = 0
        self._frames_r = 0
        self._close_time_l = None
        self._close_time_r = None
