"""
tests/test_gaze.py
==================
Tests for eyora.tracking.gaze.GazeEstimator.
No camera or display required.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock

from eyora.detection import DetectionResult
from eyora.tracking.gaze import (
    GazeEstimator,
    GazeResult,
    LEFT_EYE_INNER,
    LEFT_EYE_OUTER,
    LEFT_IRIS_CENTER,
    RIGHT_EYE_INNER,
    RIGHT_EYE_OUTER,
    RIGHT_IRIS_CENTER,
)


def _make_landmark(x: float, y: float, z: float = 0.0):
    lm = MagicMock()
    lm.x = x
    lm.y = y
    lm.z = z
    return lm


def _make_478_landmarks(
    right_iris_x: float = 0.5,
    right_iris_y: float = 0.5,
    left_iris_x: float = 0.5,
    left_iris_y: float = 0.5,
) -> list:
    """Build a minimal 478-element landmark list with controllable iris positions."""
    lm = [_make_landmark(0.5, 0.5) for _ in range(478)]

    # Right eye corners
    lm[RIGHT_EYE_OUTER] = _make_landmark(0.35, 0.50)
    lm[RIGHT_EYE_INNER] = _make_landmark(0.45, 0.50)
    lm[159]             = _make_landmark(0.40, 0.46)   # top
    lm[145]             = _make_landmark(0.40, 0.54)   # bottom
    lm[RIGHT_IRIS_CENTER] = _make_landmark(right_iris_x, right_iris_y)

    # Left eye corners
    lm[LEFT_EYE_INNER]  = _make_landmark(0.55, 0.50)
    lm[LEFT_EYE_OUTER]  = _make_landmark(0.65, 0.50)
    lm[386]             = _make_landmark(0.60, 0.46)   # top
    lm[374]             = _make_landmark(0.60, 0.54)   # bottom
    lm[LEFT_IRIS_CENTER]  = _make_landmark(left_iris_x, left_iris_y)

    return lm


def _detection(landmarks=None):
    d = DetectionResult()
    if landmarks is not None:
        d.detected = True
        d.landmarks = landmarks
    return d


class TestGazeEstimatorNoFace:
    def test_no_face_returns_default(self):
        est = GazeEstimator()
        result = est.estimate(_detection())
        assert not result.valid
        assert result.gaze_x == pytest.approx(0.5)
        assert result.gaze_y == pytest.approx(0.5)
        assert result.confidence == pytest.approx(0.0)

    def test_no_face_right_left_gaze_none(self):
        result = GazeEstimator().estimate(_detection())
        assert result.right_gaze is None
        assert result.left_gaze is None


class TestGazeEstimatorWithFace:
    def test_centre_gaze_near_half(self):
        """Iris at centre of bounding box → gaze_x/y near 0.5."""
        lm = _make_478_landmarks(0.40, 0.50, 0.60, 0.50)
        result = GazeEstimator().estimate(_detection(lm))
        assert result.valid
        assert 0.3 < result.gaze_x < 0.7
        assert 0.2 < result.gaze_y < 0.8

    def test_valid_flag_set(self):
        lm = _make_478_landmarks()
        result = GazeEstimator().estimate(_detection(lm))
        assert result.valid

    def test_confidence_full_when_both_eyes(self):
        lm = _make_478_landmarks()
        result = GazeEstimator().estimate(_detection(lm))
        assert result.confidence == pytest.approx(1.0)

    def test_gaze_in_unit_range(self):
        for iris_x in [0.36, 0.40, 0.44]:
            lm = _make_478_landmarks(right_iris_x=iris_x, left_iris_x=iris_x+0.2)
            result = GazeEstimator().estimate(_detection(lm))
            assert 0.0 <= result.gaze_x <= 1.0
            assert 0.0 <= result.gaze_y <= 1.0

    def test_per_eye_gaze_populated(self):
        lm = _make_478_landmarks()
        result = GazeEstimator().estimate(_detection(lm))
        assert result.right_gaze is not None
        assert result.left_gaze is not None
        assert len(result.right_gaze) == 2
        assert len(result.left_gaze) == 2


class TestGazeEstimatorWeights:
    def test_equal_weights_gives_average(self):
        lm = _make_478_landmarks(right_iris_x=0.37, left_iris_x=0.63)
        result = GazeEstimator(eye_weight_right=0.5).estimate(_detection(lm))
        # With symmetric eyes, combined gaze should be near centre
        assert 0.3 < result.gaze_x < 0.7

    def test_right_only_weight(self):
        lm = _make_478_landmarks(right_iris_x=0.37, left_iris_x=0.63)
        r_full  = GazeEstimator(eye_weight_right=1.0).estimate(_detection(lm))
        r_left  = GazeEstimator(eye_weight_right=0.0).estimate(_detection(lm))
        # Right-only should differ from left-only
        assert r_full.gaze_x != r_left.gaze_x

    def test_weight_clamp(self):
        est = GazeEstimator(eye_weight_right=2.0)
        assert est._weight_r == pytest.approx(1.0)
        assert est._weight_l == pytest.approx(0.0)
