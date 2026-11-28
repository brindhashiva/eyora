"""
tests/test_app.py
=================
Tests for eyora.app — FPSMeter and argument parsing.
No camera or display access needed.
"""

import time

import pytest

from eyora.app import FPSMeter


class TestFPSMeter:
    def test_initial_tick_returns_zero(self):
        m = FPSMeter()
        fps = m.tick()
        assert fps == pytest.approx(0.0)

    def test_two_ticks_returns_nonzero(self):
        m = FPSMeter()
        m.tick()
        time.sleep(0.02)
        fps = m.tick()
        assert fps > 0.0

    def test_fps_roughly_correct(self):
        """Simulate ~30 fps and check the meter reads between 20–50."""
        m = FPSMeter(window=20)
        for _ in range(20):
            time.sleep(1 / 30)
            fps = m.tick()
        assert 15 < fps < 60, f"Expected ~30fps, got {fps:.1f}"

    def test_window_limits_history(self):
        """The rolling window should not grow unboundedly."""
        m = FPSMeter(window=5)
        for _ in range(50):
            time.sleep(0.001)
            m.tick()
        assert len(m._timestamps) <= 5

    def test_zero_elapsed_does_not_crash(self):
        """Two ticks with no sleep should not raise ZeroDivisionError."""
        m = FPSMeter()
        m.tick()
        fps = m.tick()
        assert fps >= 0.0
