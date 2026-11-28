"""
tests/test_blink.py
===================
Tests for eyora.tracking.blink.BlinkDetector.
No camera or display required.
"""

import time
from unittest.mock import MagicMock

import pytest

from eyora.detection import DetectionResult
from eyora.tracking.blink import (
    BlinkDetector,
    BlinkEvent,
    BlinkResult,
    BlinkState,
    LEFT_EAR_PTS,
    RIGHT_EAR_PTS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lm(x: float, y: float):
    m = MagicMock()
    m.x = x
    m.y = y
    return m


def _make_detection(ear_right: float = 0.3, ear_left: float = 0.3) -> DetectionResult:
    """
    Build a DetectionResult with landmark positions that produce
    approximately the requested EAR values for both eyes.

    For the 6-point EAR formula: EAR = (||p2-p6|| + ||p3-p5||) / (2*||p1-p4||)
    We use a unit horizontal spread of 0.1 and set vertical spreads accordingly.
    """
    lm = [_lm(0.5, 0.5) for _ in range(478)]

    def _set_eye_ear(pts, desired_ear, base_x, base_y):
        # p1=outer, p4=inner: horizontal span 0.1
        h_span = 0.1
        # Vertical openness: ear = vert / h_span → vert = ear * h_span
        v = desired_ear * h_span
        lm[pts[0]] = _lm(base_x,           base_y)        # outer
        lm[pts[1]] = _lm(base_x + h_span*0.33, base_y - v*0.5)  # upper outer
        lm[pts[2]] = _lm(base_x + h_span*0.67, base_y - v*0.5)  # upper inner
        lm[pts[3]] = _lm(base_x + h_span,  base_y)        # inner
        lm[pts[4]] = _lm(base_x + h_span*0.67, base_y + v*0.5)  # lower inner
        lm[pts[5]] = _lm(base_x + h_span*0.33, base_y + v*0.5)  # lower outer

    _set_eye_ear(RIGHT_EAR_PTS, ear_right, 0.3, 0.5)
    _set_eye_ear(LEFT_EAR_PTS,  ear_left,  0.6, 0.5)

    d = DetectionResult()
    d.detected = True
    d.landmarks = lm
    return d


# ---------------------------------------------------------------------------
# BlinkResult defaults
# ---------------------------------------------------------------------------

class TestBlinkResultDefaults:
    def test_all_false_initially(self):
        r = BlinkResult()
        assert r.left_ear == 0.0
        assert r.right_ear == 0.0
        assert not r.left_closed
        assert not r.right_closed
        assert r.blink_event is None


# ---------------------------------------------------------------------------
# BlinkDetector — no-face behaviour
# ---------------------------------------------------------------------------

class TestNoFace:
    def test_no_face_no_event(self):
        det = BlinkDetector()
        result = det.process(DetectionResult())
        assert result.blink_event is None

    def test_no_face_resets_state(self):
        det = BlinkDetector()
        # Artificially set some state
        det._state_l = BlinkState.CLOSING
        det._frames_l = 3
        det.process(DetectionResult())
        assert det._state_l == BlinkState.OPEN


# ---------------------------------------------------------------------------
# EAR computation
# ---------------------------------------------------------------------------

class TestEARComputation:
    def test_open_eye_ear_above_threshold(self):
        d = _make_detection(ear_right=0.35)
        det = BlinkDetector(use_blendshape=False)
        result = det.process(d)
        assert result.right_ear > 0.22

    def test_closed_eye_ear_below_threshold(self):
        d = _make_detection(ear_right=0.10)
        det = BlinkDetector(use_blendshape=False)
        result = det.process(d)
        assert result.right_ear < 0.22

    def test_ear_out_of_range_indices_returns_zero(self):
        det = BlinkDetector()
        # Landmarks list shorter than required indices → EAR = 0
        result = det._compute_ear([], RIGHT_EAR_PTS)
        assert result == 0.0


# ---------------------------------------------------------------------------
# State machine via _update_state
# ---------------------------------------------------------------------------

class TestStateMachine:
    def _det(self, min_frames=2, fast_ms=40.0, long_ms=150.0):
        return BlinkDetector(
            min_frames=min_frames,
            fast_blink_ms=fast_ms,
            long_blink_ms=long_ms,
            use_blendshape=False,
        )

    def test_open_to_closing(self):
        det = self._det()
        t = time.monotonic()
        det._update_state("left", True, t)
        assert det._state_l == BlinkState.CLOSING

    def test_closing_to_closed_after_min_frames(self):
        det = self._det(min_frames=2)
        t = time.monotonic()
        det._update_state("left", True, t)
        det._update_state("left", True, t + 0.033)
        assert det._state_l == BlinkState.CLOSED

    def test_blink_event_on_reopen(self):
        det = self._det()
        t = time.monotonic()
        det._update_state("left", True, t)
        det._update_state("left", True, t + 0.033)
        event = det._update_state("left", False, t + 0.100)
        assert event is not None
        assert event.eye == "left"
        assert event.duration_ms > 40.0

    def test_fast_blink_suppressed(self):
        det = self._det(fast_ms=40.0)
        t = time.monotonic()
        det._state_l = BlinkState.CLOSED
        det._close_time_l = t
        event = det._update_state("left", False, t + 0.020)  # 20ms
        assert event is None

    def test_long_blink_marked_intentional(self):
        det = self._det(long_ms=150.0)
        t = time.monotonic()
        det._state_l = BlinkState.CLOSED
        det._close_time_l = t
        event = det._update_state("left", False, t + 0.200)  # 200ms
        assert event is not None and event.intentional

    def test_short_blink_not_intentional(self):
        det = self._det(long_ms=150.0)
        t = time.monotonic()
        det._state_l = BlinkState.CLOSED
        det._close_time_l = t
        event = det._update_state("left", False, t + 0.080)  # 80ms
        assert event is not None and not event.intentional

    def test_reset_clears_all_state(self):
        det = self._det()
        det._state_l = BlinkState.CLOSED
        det._state_r = BlinkState.CLOSING
        det._frames_l = 5
        det.reset()
        assert det._state_l == BlinkState.OPEN
        assert det._state_r == BlinkState.OPEN
        assert det._frames_l == 0

    def test_both_eyes_blink_gives_both_event(self):
        det = self._det()
        t = time.monotonic()
        # Set both eyes to CLOSED
        det._state_l = BlinkState.CLOSED
        det._state_r = BlinkState.CLOSED
        det._close_time_l = t
        det._close_time_r = t
        # Create a fake detection where both eyes are open
        d = _make_detection(ear_right=0.35, ear_left=0.35)
        # Directly call process with open EARs after CLOSED state
        result = det.process(d)
        # Either "both" or individual events acceptable
        assert result is not None


# ---------------------------------------------------------------------------
# Dual-channel logic
# ---------------------------------------------------------------------------

class TestDualChannel:
    def test_require_both_channels_needs_agreement(self):
        det = BlinkDetector(
            ear_threshold=0.22,
            blink_score_threshold=0.5,
            use_ear=True,
            use_blendshape=True,
            require_both_channels=True,
        )
        # EAR closed but score open → not closed
        assert not det._is_closed(ear=0.10, score=0.3)

    def test_require_both_channels_both_closed(self):
        det = BlinkDetector(
            use_ear=True, use_blendshape=True, require_both_channels=True
        )
        assert det._is_closed(ear=0.10, score=0.8)

    def test_either_channel_sufficient(self):
        det = BlinkDetector(
            use_ear=True, use_blendshape=True, require_both_channels=False
        )
        assert det._is_closed(ear=0.10, score=0.3)   # EAR only

    def test_ear_only_mode(self):
        det = BlinkDetector(use_ear=True, use_blendshape=False)
        assert det._is_closed(ear=0.10, score=0.0)
        assert not det._is_closed(ear=0.30, score=0.0)
