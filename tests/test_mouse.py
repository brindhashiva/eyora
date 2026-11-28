"""
tests/test_mouse.py
===================
Tests for eyora.control.mouse.MouseController.

Offline tests cover everything that doesn't require a real X11 display.
Live tests (marked) run only when DISPLAY is available and Xlib connects.
"""

from __future__ import annotations

import os
import time

import pytest

from eyora.control.mouse import MouseButton, MouseController


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def xlib_available() -> bool:
    """True if we can open an Xlib display."""
    try:
        from Xlib import display as xd
        d = xd.Display(os.environ.get("DISPLAY", ":0"))
        d.close()
        return True
    except Exception:
        return False


LIVE = pytest.mark.skipif(not xlib_available(), reason="No X11 display available")


# ---------------------------------------------------------------------------
# Offline tests
# ---------------------------------------------------------------------------

class TestMouseButtonEnum:
    def test_values(self):
        assert int(MouseButton.LEFT)   == 1
        assert int(MouseButton.MIDDLE) == 2
        assert int(MouseButton.RIGHT)  == 3
        assert int(MouseButton.SCROLL_UP)   == 4
        assert int(MouseButton.SCROLL_DOWN) == 5


class TestMouseControllerOffline:
    def test_is_open_before_open(self):
        mc = MouseController()
        assert not mc.is_open

    def test_paused_before_open(self):
        mc = MouseController()
        assert not mc.paused

    def test_screen_size_default(self):
        mc = MouseController()
        assert mc.screen_size == (1920, 1080)

    def test_move_to_before_open_no_crash(self):
        mc = MouseController()
        mc.move_to(100, 100)   # _backend is None → no-op

    def test_click_before_open_returns_false(self):
        mc = MouseController()
        assert mc.click(MouseButton.LEFT) is False

    def test_pause_resume_before_open(self):
        mc = MouseController()
        mc.pause()
        assert mc.paused
        mc.resume()
        assert not mc.paused

    def test_close_without_open_safe(self):
        mc = MouseController()
        mc.close()   # must not raise
        assert not mc.is_open

    def test_double_close_safe(self):
        mc = MouseController()
        mc.close()
        mc.close()

    def test_paused_move_is_noop(self):
        mc = MouseController()
        mc.pause()
        mc.move_to(500, 500)   # no backend, no crash
        assert mc.paused

    def test_get_position_before_open(self):
        mc = MouseController()
        pos = mc.get_position()
        assert pos == (0, 0)


# ---------------------------------------------------------------------------
# Live tests
# ---------------------------------------------------------------------------

@LIVE
class TestMouseControllerLive:
    def test_open_and_close(self):
        with MouseController() as mc:
            assert mc.is_open
            assert mc.screen_size[0] > 0
            assert mc.screen_size[1] > 0
        assert not mc.is_open

    def test_get_position_returns_valid_coords(self):
        with MouseController() as mc:
            x, y = mc.get_position()
            assert 0 <= x <= mc.screen_size[0]
            assert 0 <= y <= mc.screen_size[1]

    def test_move_to_updates_position(self):
        with MouseController(failsafe_pixels=0) as mc:
            sw, sh = mc.screen_size
            cx, cy = sw // 2, sh // 2
            mc.move_to(cx, cy)
            time.sleep(0.05)
            px, py = mc.get_position()
            assert abs(px - cx) <= 3
            assert abs(py - cy) <= 3

    def test_move_clamps_to_screen(self):
        with MouseController(failsafe_pixels=0) as mc:
            mc.move_to(99999, 99999)
            time.sleep(0.05)
            px, py = mc.get_position()
            assert px <= mc.screen_size[0]
            assert py <= mc.screen_size[1]

    def test_pause_prevents_move(self):
        with MouseController(failsafe_pixels=0) as mc:
            sw, sh = mc.screen_size
            mc.move_to(sw // 2, sh // 2)
            time.sleep(0.05)
            start = mc.get_position()
            mc.pause()
            mc.move_to(10, 10)
            time.sleep(0.05)
            after = mc.get_position()
            assert after == start
            mc.resume()

    def test_failsafe_pauses_tracking(self):
        with MouseController(failsafe_pixels=20) as mc:
            mc.move_to(5, 5)   # inside failsafe zone
            assert mc.paused
            mc.resume()

    def test_click_debounce(self):
        with MouseController(click_interval=0.5) as mc:
            r1 = mc.click(MouseButton.LEFT)
            r2 = mc.click(MouseButton.LEFT)   # too soon
            assert r1 is True
            assert r2 is False

    def test_click_after_interval(self):
        with MouseController(click_interval=0.05) as mc:
            mc.click(MouseButton.LEFT)
            time.sleep(0.06)
            r2 = mc.click(MouseButton.LEFT)
            assert r2 is True

    def test_scroll_no_crash(self):
        with MouseController() as mc:
            mc.scroll(direction=-1, clicks=2)
            mc.scroll(direction=1,  clicks=2)
