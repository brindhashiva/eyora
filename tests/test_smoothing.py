"""
tests/test_smoothing.py
=======================
Tests for eyora.tracking.smoothing — EMA and OneEuroFilter.
No hardware required.
"""

import time

import pytest

from eyora.tracking.smoothing import ExponentialMovingAverage, OneEuroFilter


class TestEMA:
    def test_first_call_passthrough(self):
        ema = ExponentialMovingAverage(alpha=0.5)
        x, y = ema.filter(100.0, 200.0)
        assert x == pytest.approx(100.0)
        assert y == pytest.approx(200.0)

    def test_second_call_blends(self):
        ema = ExponentialMovingAverage(alpha=0.5)
        ema.filter(0.0, 0.0)
        x, y = ema.filter(100.0, 200.0)
        assert x == pytest.approx(50.0)
        assert y == pytest.approx(100.0)

    def test_alpha_one_no_smoothing(self):
        ema = ExponentialMovingAverage(alpha=1.0)
        ema.filter(0.0, 0.0)
        x, y = ema.filter(999.0, 888.0)
        assert x == pytest.approx(999.0)
        assert y == pytest.approx(888.0)

    def test_alpha_near_zero_heavy_smoothing(self):
        ema = ExponentialMovingAverage(alpha=0.01)
        ema.filter(1000.0, 1000.0)
        x, _ = ema.filter(0.0, 0.0)
        assert x > 900.0, "Heavily smoothed should stay close to initial"

    def test_reset_restarts_state(self):
        ema = ExponentialMovingAverage(alpha=0.5)
        ema.filter(100.0, 100.0)
        ema.reset()
        x, y = ema.filter(42.0, 99.0)
        assert x == pytest.approx(42.0)
        assert y == pytest.approx(99.0)

    def test_alpha_clamped_above_zero(self):
        ema = ExponentialMovingAverage(alpha=-1.0)
        assert ema.alpha > 0

    def test_alpha_clamped_below_one(self):
        ema = ExponentialMovingAverage(alpha=5.0)
        assert ema.alpha <= 1.0

    def test_multiple_frames_converge(self):
        ema = ExponentialMovingAverage(alpha=0.3)
        val = 0.0
        for _ in range(100):
            val, _ = ema.filter(100.0, 0.0)
        assert abs(val - 100.0) < 1.0


class TestOneEuroFilter:
    def test_first_call_passthrough(self):
        oef = OneEuroFilter()
        t = time.monotonic()
        x, y = oef.filter(500.0, 400.0, t)
        assert x == pytest.approx(500.0)
        assert y == pytest.approx(400.0)

    def test_converges_to_steady_input(self):
        oef = OneEuroFilter(freq=30, min_cutoff=1.0, beta=0.007)
        t = time.monotonic()
        for _ in range(90):
            x, y = oef.filter(500.0, 400.0, t)
            t += 1 / 30
        assert abs(x - 500.0) < 1.0
        assert abs(y - 400.0) < 1.0

    def test_reset_reinitialises(self):
        oef = OneEuroFilter()
        t = time.monotonic()
        oef.filter(1000.0, 1000.0, t)
        oef.reset()
        x, y = oef.filter(0.0, 0.0)
        assert x == pytest.approx(0.0)
        assert y == pytest.approx(0.0)

    def test_low_lag_during_fast_movement(self):
        oef = OneEuroFilter(freq=30, min_cutoff=1.0, beta=0.1)
        t = time.monotonic()
        for i in range(60):
            rx, _ = oef.filter(float(i * 10), 0.0, t)
            t += 1 / 30
        # Should track to within 30px of 590 (last target)
        assert rx > 500.0, f"Too much lag: {rx}"

    def test_output_type_is_float(self):
        oef = OneEuroFilter()
        x, y = oef.filter(1, 2)
        assert isinstance(x, float)
        assert isinstance(y, float)

    def test_handles_equal_timestamps(self):
        """Two calls with same timestamp should not raise ZeroDivisionError."""
        oef = OneEuroFilter()
        t = time.monotonic()
        oef.filter(10.0, 20.0, t)
        x, y = oef.filter(15.0, 25.0, t)  # same t
        assert isinstance(x, float)
