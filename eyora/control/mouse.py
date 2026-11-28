"""
eyora.control.mouse
===================
Low-level cursor movement and click control using X11 (Xlib/XTest).

This module provides a cross-platform-friendly interface backed by
Xlib on Linux.  It performs actual OS-level cursor movement and button
events without requiring root access or udev rules.

Supported operations
--------------------
- move_to(x, y)         — absolute cursor position
- move_by(dx, dy)       — relative cursor movement
- click(button)         — single click (left/right/middle)
- double_click(button)  — double click
- press(button)         — button press (hold)
- release(button)       — button release
- scroll(direction, clicks) — vertical scroll

Safety features
---------------
- FAILSAFE zone: if the cursor is moved to the top-left corner (within
  failsafe_pixels of origin) all actions are silently skipped, giving
  the user a physical escape mechanism.
- PAUSE flag: when paused, all move/click calls are no-ops.
- Coordinate clamping to screen bounds.
"""

from __future__ import annotations

import logging
import os
import time
from enum import IntEnum
from typing import Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Button constants
# ---------------------------------------------------------------------------

class MouseButton(IntEnum):
    LEFT   = 1
    MIDDLE = 2
    RIGHT  = 3
    SCROLL_UP   = 4
    SCROLL_DOWN = 5


# ---------------------------------------------------------------------------
# Backend — Xlib/XTest
# ---------------------------------------------------------------------------

class _XlibBackend:
    """X11 mouse backend using python3-Xlib and the XTest extension."""

    def __init__(self) -> None:
        from Xlib import X, display
        from Xlib.ext import xtest
        self._X = X
        self._xtest = xtest
        self._display = display.Display(os.environ.get("DISPLAY", ":0"))
        self._root = self._display.screen().root
        screen = self._display.screen()
        self.screen_width  = screen.width_in_pixels
        self.screen_height = screen.height_in_pixels
        logger.debug(
            "Xlib backend ready. Screen: %dx%d",
            self.screen_width, self.screen_height,
        )

    def get_position(self) -> tuple[int, int]:
        ptr = self._root.query_pointer()
        return ptr.root_x, ptr.root_y

    def move_to(self, x: int, y: int) -> None:
        # warp_pointer works on both X11 and XWayland composited sessions;
        # fake_input(MotionNotify) is unreliable under Mutter/XWayland.
        self._root.warp_pointer(x, y)
        self._display.sync()

    def click(self, button: int) -> None:
        d, X, xt = self._display, self._X, self._xtest
        xt.fake_input(d, X.ButtonPress,   detail=button)
        d.sync()
        time.sleep(0.01)
        xt.fake_input(d, X.ButtonRelease, detail=button)
        d.sync()

    def press(self, button: int) -> None:
        self._xtest.fake_input(self._display, self._X.ButtonPress, detail=button)
        self._display.sync()

    def release(self, button: int) -> None:
        self._xtest.fake_input(self._display, self._X.ButtonRelease, detail=button)
        self._display.sync()

    def close(self) -> None:
        self._display.close()


# ---------------------------------------------------------------------------
# MouseController
# ---------------------------------------------------------------------------

class MouseController:
    """
    High-level cursor and click controller.

    Parameters
    ----------
    failsafe_pixels : int
        Radius of the top-left failsafe zone.  Any move into this area
        pauses control immediately.  Set to 0 to disable.
    click_interval : float
        Minimum seconds between consecutive clicks (debounce).
    double_click_interval : float
        Maximum seconds between two clicks to register as double-click.
    """

    def __init__(
        self,
        failsafe_pixels: int = 10,
        click_interval: float = 0.3,
        double_click_interval: float = 0.4,
    ) -> None:
        self._failsafe_px = failsafe_pixels
        self._click_interval = click_interval
        self._dbl_interval = double_click_interval

        self._backend: Optional[_XlibBackend] = None
        self._paused = False
        self._last_click_time = 0.0
        self._screen_w = 1920
        self._screen_h = 1080

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> None:
        """Initialise the X11 backend."""
        self._backend = _XlibBackend()
        self._screen_w = self._backend.screen_width
        self._screen_h = self._backend.screen_height
        logger.info(
            "MouseController ready. Screen: %dx%d. Failsafe: %dpx corner.",
            self._screen_w, self._screen_h, self._failsafe_px,
        )

    def close(self) -> None:
        """Release X11 resources."""
        if self._backend is not None:
            try:
                self._backend.close()
            except Exception:
                pass
            self._backend = None
            logger.info("MouseController closed.")

    @property
    def is_open(self) -> bool:
        return self._backend is not None

    @property
    def screen_size(self) -> tuple[int, int]:
        return (self._screen_w, self._screen_h)

    # ------------------------------------------------------------------
    # Pause / resume
    # ------------------------------------------------------------------

    @property
    def paused(self) -> bool:
        return self._paused

    def pause(self) -> None:
        self._paused = True
        logger.info("Mouse control paused.")

    def resume(self) -> None:
        self._paused = False
        logger.info("Mouse control resumed.")

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def move_to(self, x: float, y: float) -> None:
        """
        Move cursor to absolute screen coordinates (x, y).

        Coordinates are clamped to screen bounds.  If the target falls
        within the failsafe corner, tracking is paused automatically.
        """
        if self._paused or self._backend is None:
            return

        xi = int(max(0, min(self._screen_w - 1, round(x))))
        yi = int(max(0, min(self._screen_h - 1, round(y))))

        # Failsafe: corner escape
        if (self._failsafe_px > 0
                and xi < self._failsafe_px
                and yi < self._failsafe_px):
            logger.warning(
                "Failsafe triggered! Cursor moved to corner (%d,%d). "
                "Eye tracking paused. Move cursor away to resume.",
                xi, yi,
            )
            self._paused = True
            return

        self._backend.move_to(xi, yi)

    def move_by(self, dx: float, dy: float) -> None:
        """Move cursor by (dx, dy) pixels relative to current position."""
        if self._paused or self._backend is None:
            return
        cx, cy = self._backend.get_position()
        self.move_to(cx + dx, cy + dy)

    def get_position(self) -> tuple[int, int]:
        """Return current cursor position."""
        if self._backend is None:
            return (0, 0)
        return self._backend.get_position()

    # ------------------------------------------------------------------
    # Clicks
    # ------------------------------------------------------------------

    def click(
        self,
        button: MouseButton = MouseButton.LEFT,
        force: bool = False,
    ) -> bool:
        """
        Perform a single mouse click with debounce.

        Parameters
        ----------
        button : MouseButton
            Which button to click.
        force : bool
            If True, bypass the debounce interval check.

        Returns
        -------
        bool
            True if the click was performed, False if debounced or paused.
        """
        if self._paused or self._backend is None:
            return False

        now = time.monotonic()
        if not force and (now - self._last_click_time) < self._click_interval:
            return False

        self._backend.click(int(button))
        self._last_click_time = now
        logger.debug("Click: %s at %s", button.name, self.get_position())
        return True

    def double_click(self, button: MouseButton = MouseButton.LEFT) -> bool:
        """Perform a double-click (two clicks with minimal delay)."""
        if self._paused or self._backend is None:
            return False
        self._backend.click(int(button))
        time.sleep(0.05)
        self._backend.click(int(button))
        self._last_click_time = time.monotonic()
        logger.debug("Double-click: %s", button.name)
        return True

    def press(self, button: MouseButton = MouseButton.LEFT) -> None:
        """Hold a mouse button down (for drag-and-drop)."""
        if self._paused or self._backend is None:
            return
        self._backend.press(int(button))
        logger.debug("Press: %s", button.name)

    def release(self, button: MouseButton = MouseButton.LEFT) -> None:
        """Release a held mouse button."""
        if self._backend is None:
            return
        self._backend.release(int(button))
        logger.debug("Release: %s", button.name)

    def scroll(self, direction: int = -1, clicks: int = 3) -> None:
        """
        Scroll vertically.

        Parameters
        ----------
        direction : int
            -1 = scroll down, +1 = scroll up.
        clicks : int
            Number of scroll events to fire.
        """
        if self._paused or self._backend is None:
            return
        button = MouseButton.SCROLL_UP if direction > 0 else MouseButton.SCROLL_DOWN
        for _ in range(abs(clicks)):
            self._backend.click(int(button))
        logger.debug("Scroll: direction=%d clicks=%d", direction, clicks)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "MouseController":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False
