"""
eyora.tracking.smoothing
========================
Cursor position smoothing filters for stable gaze-to-cursor mapping.

Gaze estimates from MediaPipe are inherently noisy — the iris landmark
positions jitter frame-to-frame even when the user is holding their gaze
still.  Applying a smoothing filter before moving the cursor prevents
uncomfortable rapid micro-movements.

Two filters are implemented:

1. ExponentialMovingAverage (EMA)
   Simple one-pole low-pass filter.  Cheap, adds latency proportional to
   the smoothing factor.  Good for low-spec machines.

2. OneEuroFilter
   Adaptive low-pass filter (Casiez et al., 2012).  Reduces lag during fast
   movements while still suppressing jitter when the user is stationary.
   Preferred filter for real-time gaze control.

Usage
-----
    smoother = OneEuroFilter(freq=30, min_cutoff=1.0, beta=0.007)
    sx, sy = smoother.filter(raw_x, raw_y)

Both filters accept and return values in screen-pixel coordinates.
"""

from __future__ import annotations

import math
import time
from typing import Optional


# ---------------------------------------------------------------------------
# EMA — Exponential Moving Average
# ---------------------------------------------------------------------------

class ExponentialMovingAverage:
    """
    Two-dimensional exponential moving average smoother.

    Parameters
    ----------
    alpha : float
        Smoothing factor in (0, 1].
        High alpha (→ 1) = less smoothing, more responsive.
        Low alpha (→ 0) = more smoothing, more lag.
        Default 0.3 is a good starting point for 30 fps gaze.
    """

    def __init__(self, alpha: float = 0.3) -> None:
        self.alpha = max(1e-4, min(1.0, alpha))
        self._x: Optional[float] = None
        self._y: Optional[float] = None

    def filter(self, x: float, y: float) -> tuple[float, float]:
        """Apply EMA and return the smoothed (x, y)."""
        if self._x is None:
            self._x, self._y = x, y
            return x, y
        self._x = self.alpha * x + (1.0 - self.alpha) * self._x
        self._y = self.alpha * y + (1.0 - self.alpha) * self._y
        return self._x, self._y

    def reset(self) -> None:
        """Reset filter state (e.g., after face is lost and re-detected)."""
        self._x = None
        self._y = None


# ---------------------------------------------------------------------------
# One Euro Filter
# ---------------------------------------------------------------------------

class _LowPassFilter:
    """Single-channel one-pole low-pass filter (internal helper)."""

    def __init__(self, alpha: float = 1.0) -> None:
        self._alpha = alpha
        self._value: Optional[float] = None

    def filter(self, x: float, alpha: Optional[float] = None) -> float:
        a = alpha if alpha is not None else self._alpha
        if self._value is None:
            self._value = float(x)
            return float(x)
        self._value = a * float(x) + (1.0 - a) * self._value
        return self._value

    @property
    def value(self) -> Optional[float]:
        return self._value

    def reset(self) -> None:
        self._value = None


def _alpha_from_cutoff(cutoff: float, dt: float) -> float:
    """Convert a cutoff frequency (Hz) and time delta (s) to alpha."""
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / max(dt, 1e-10))


class _OneEuroChannel:
    """Single-channel One Euro Filter."""

    def __init__(
        self,
        freq: float,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self._freq = freq
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._d_cutoff = d_cutoff
        self._x_lp = _LowPassFilter()
        self._dx_lp = _LowPassFilter()
        self._last_time: Optional[float] = None

    def filter(self, x: float, timestamp: Optional[float] = None) -> float:
        now = timestamp if timestamp is not None else time.monotonic()
        if self._last_time is None:
            self._last_time = now
            self._x_lp.filter(x)
            self._dx_lp.filter(0.0)
            return float(x)

        dt = max(now - self._last_time, 1e-6)
        self._last_time = now

        # Derivative estimate
        prev = self._x_lp.value or x
        dx_raw = (x - prev) / dt
        d_alpha = _alpha_from_cutoff(self._d_cutoff, dt)
        dx = self._dx_lp.filter(dx_raw, d_alpha)

        # Adaptive cutoff: raise cutoff when the signal moves fast
        cutoff = self._min_cutoff + self._beta * abs(dx)
        x_alpha = _alpha_from_cutoff(cutoff, dt)
        return self._x_lp.filter(x, x_alpha)

    def reset(self) -> None:
        self._x_lp.reset()
        self._dx_lp.reset()
        self._last_time = None


class OneEuroFilter:
    """
    Two-dimensional One Euro adaptive low-pass filter.

    Recommended for gaze-to-cursor smoothing: suppresses jitter at rest
    while remaining responsive during fast intentional movements.

    Parameters
    ----------
    freq : float
        Expected input frequency in Hz (e.g. 30 for a 30 fps webcam).
        Used only as an initial estimate — the filter adapts to actual dt.
    min_cutoff : float
        Minimum cutoff frequency in Hz.  Lower = more smoothing at rest.
        Typical range: 0.5 – 2.0.  Default 1.0.
    beta : float
        Speed coefficient.  Higher = less lag during fast movement.
        Typical range: 0.001 – 0.1.  Default 0.007.
    d_cutoff : float
        Cutoff for the derivative low-pass filter.  Usually left at 1.0.

    Reference
    ---------
    Casiez, Roussel, Vogel (2012). "1€ Filter: A Simple Speed-based
    Low-pass Filter for Noisy Input in Interactive Systems." CHI '12.
    """

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self._x_filter = _OneEuroChannel(freq, min_cutoff, beta, d_cutoff)
        self._y_filter = _OneEuroChannel(freq, min_cutoff, beta, d_cutoff)

    def filter(
        self,
        x: float,
        y: float,
        timestamp: Optional[float] = None,
    ) -> tuple[float, float]:
        """
        Filter (x, y) and return smoothed (sx, sy).

        Parameters
        ----------
        x, y : float
            Raw input coordinates (pixels or normalised).
        timestamp : float | None
            Monotonic timestamp in seconds.  If None, time.monotonic() is used.
        """
        sx = self._x_filter.filter(x, timestamp)
        sy = self._y_filter.filter(y, timestamp)
        return sx, sy

    def reset(self) -> None:
        """Reset both channel filters (call when face is lost)."""
        self._x_filter.reset()
        self._y_filter.reset()
