"""
eyora.config
============
Application configuration and user-preference persistence.

Settings are stored as JSON in the user's home directory:
  ~/.config/eyora/settings.json

Each setting has a sensible default so the app works out of the box
with zero configuration.
"""

from __future__ import annotations

import json
import logging
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default settings
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    # Camera
    "camera_index": 0,
    "camera_width": 640,
    "camera_height": 480,
    "camera_fps": 30,
    "camera_mirror": True,
    # Face detection
    "detection_confidence": 0.7,
    "tracking_confidence": 0.7,
    # Gaze / cursor  (Phase 2+)
    "cursor_sensitivity": 1.0,   # multiplier for gaze-to-cursor mapping
    "smoothing_factor": 0.5,     # 0 = no smoothing, 1 = max smoothing
    # Click behaviour  (Phase 3+)
    "blink_click_enabled": True,
    "blink_threshold": 0.22,     # EAR below this = blink
    "blink_frames": 3,           # consecutive frames to confirm blink
    "dwell_click_enabled": False,
    "dwell_time_ms": 1000,
    # Scroll  (Phase 3+)
    "scroll_enabled": False,
    # UI
    "show_landmarks": True,
    "show_fps": True,
    "tracking_enabled": True,
}

# Config file location
_CONFIG_DIR = Path.home() / ".config" / "eyora"
_CONFIG_FILE = _CONFIG_DIR / "settings.json"


# ---------------------------------------------------------------------------
# Settings class
# ---------------------------------------------------------------------------

class Settings:
    """
    Manages application settings with JSON persistence.

    Usage
    -----
    settings = Settings()          # loads from disk (or creates defaults)
    settings.get("camera_index")   # read a value
    settings.set("show_fps", False)  # update a value
    settings.save()                # persist to disk
    """

    def __init__(self, config_path: Path | None = None) -> None:
        self._path = config_path or _CONFIG_FILE
        self._data: dict[str, Any] = deepcopy(DEFAULTS)
        self.load()

    # ------------------------------------------------------------------
    # Load / save
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load settings from disk.  Missing keys fall back to defaults."""
        if not self._path.exists():
            logger.info("No config file found at %s — using defaults.", self._path)
            return

        try:
            with open(self._path, "r", encoding="utf-8") as fh:
                on_disk: dict[str, Any] = json.load(fh)
            # Merge: on-disk values override defaults, unknown keys are ignored
            for key, value in on_disk.items():
                if key in DEFAULTS:
                    self._data[key] = value
                else:
                    logger.warning("Ignoring unknown config key: %r", key)
            logger.info("Settings loaded from %s", self._path)
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not load settings (%s). Using defaults.", exc)

    def save(self) -> None:
        """Persist current settings to disk."""
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2)
            logger.info("Settings saved to %s", self._path)
        except OSError as exc:
            logger.error("Could not save settings: %s", exc)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        """Return the value for *key*, or *default* if key doesn't exist."""
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Update *key* to *value* (in memory; call save() to persist)."""
        if key not in DEFAULTS:
            raise KeyError(f"Unknown setting key: {key!r}")
        self._data[key] = value

    def reset_to_defaults(self) -> None:
        """Reset all settings to their default values."""
        self._data = deepcopy(DEFAULTS)
        logger.info("Settings reset to defaults.")

    def as_dict(self) -> dict[str, Any]:
        """Return a shallow copy of the current settings dict."""
        return dict(self._data)

    # ------------------------------------------------------------------
    # Convenience properties (avoids string key typos in callers)
    # ------------------------------------------------------------------

    @property
    def camera_index(self) -> int:
        return int(self._data["camera_index"])

    @property
    def camera_width(self) -> int:
        return int(self._data["camera_width"])

    @property
    def camera_height(self) -> int:
        return int(self._data["camera_height"])

    @property
    def camera_fps(self) -> int:
        return int(self._data["camera_fps"])

    @property
    def camera_mirror(self) -> bool:
        return bool(self._data["camera_mirror"])

    @property
    def detection_confidence(self) -> float:
        return float(self._data["detection_confidence"])

    @property
    def tracking_confidence(self) -> float:
        return float(self._data["tracking_confidence"])

    @property
    def show_landmarks(self) -> bool:
        return bool(self._data["show_landmarks"])

    @property
    def show_fps(self) -> bool:
        return bool(self._data["show_fps"])

    @property
    def tracking_enabled(self) -> bool:
        return bool(self._data["tracking_enabled"])
