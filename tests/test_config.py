"""
tests/test_config.py
====================
Unit tests for eyora.config.Settings.

No camera, display, or network access required — purely in-memory / temp-file.
"""

import json
import tempfile
from pathlib import Path

import pytest

from eyora.config import DEFAULTS, Settings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_settings(overrides: dict | None = None) -> tuple[Settings, Path]:
    """Create a Settings instance backed by a temp file, optionally with overrides pre-written."""
    tmp = Path(tempfile.mktemp(suffix=".json"))
    if overrides is not None:
        tmp.write_text(json.dumps(overrides), encoding="utf-8")
    settings = Settings(config_path=tmp)
    return settings, tmp


# ---------------------------------------------------------------------------
# Default value tests
# ---------------------------------------------------------------------------

class TestDefaults:
    def test_all_default_keys_present(self):
        s, _ = make_settings()
        for key in DEFAULTS:
            assert s.get(key) is not None or DEFAULTS[key] is None, \
                f"Key {key!r} returned None but default is {DEFAULTS[key]!r}"

    def test_camera_index_default(self):
        s, _ = make_settings()
        assert s.camera_index == 0

    def test_camera_width_default(self):
        s, _ = make_settings()
        assert s.camera_width == 640

    def test_camera_height_default(self):
        s, _ = make_settings()
        assert s.camera_height == 480

    def test_camera_fps_default(self):
        s, _ = make_settings()
        assert s.camera_fps == 30

    def test_camera_mirror_default(self):
        s, _ = make_settings()
        assert s.camera_mirror is True

    def test_show_fps_default(self):
        s, _ = make_settings()
        assert s.show_fps is True

    def test_show_landmarks_default(self):
        s, _ = make_settings()
        assert s.show_landmarks is True

    def test_tracking_enabled_default(self):
        s, _ = make_settings()
        assert s.tracking_enabled is True

    def test_detection_confidence_default(self):
        s, _ = make_settings()
        assert s.detection_confidence == pytest.approx(0.7)

    def test_tracking_confidence_default(self):
        s, _ = make_settings()
        assert s.tracking_confidence == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# get / set tests
# ---------------------------------------------------------------------------

class TestGetSet:
    def test_set_and_get_known_key(self):
        s, _ = make_settings()
        s.set("camera_index", 2)
        assert s.get("camera_index") == 2

    def test_set_unknown_key_raises(self):
        s, _ = make_settings()
        with pytest.raises(KeyError, match="Unknown setting key"):
            s.set("nonexistent_key", 42)

    def test_get_missing_key_returns_default(self):
        s, _ = make_settings()
        result = s.get("totally_missing", "fallback")
        assert result == "fallback"

    def test_set_bool_value(self):
        s, _ = make_settings()
        s.set("show_fps", False)
        assert s.get("show_fps") is False

    def test_set_float_value(self):
        s, _ = make_settings()
        s.set("cursor_sensitivity", 1.5)
        assert s.get("cursor_sensitivity") == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_save_creates_file(self):
        s, path = make_settings()
        assert not path.exists()
        s.save()
        assert path.exists()
        path.unlink()

    def test_save_and_reload(self):
        s, path = make_settings()
        s.set("camera_index", 1)
        s.set("show_fps", False)
        s.save()

        # Load fresh instance from same file
        s2 = Settings(config_path=path)
        assert s2.camera_index == 1
        assert s2.show_fps is False
        path.unlink()

    def test_load_from_partial_file_keeps_defaults(self):
        """A config file with only some keys should fill the rest from defaults."""
        s, path = make_settings(overrides={"camera_index": 1})
        # All other keys should still be at defaults
        assert s.camera_width == DEFAULTS["camera_width"]
        assert s.show_fps == DEFAULTS["show_fps"]

    def test_load_ignores_unknown_keys(self):
        """Unknown keys in the config file should be silently ignored."""
        s, _ = make_settings(overrides={"camera_index": 0, "unknown_future_key": 99})
        assert s.get("unknown_future_key") is None

    def test_malformed_json_falls_back_to_defaults(self):
        tmp = Path(tempfile.mktemp(suffix=".json"))
        tmp.write_text("{ this is not json", encoding="utf-8")
        s = Settings(config_path=tmp)
        assert s.camera_index == DEFAULTS["camera_index"]
        tmp.unlink()

    def test_missing_config_file_uses_defaults(self):
        """No file → all defaults, no error."""
        path = Path(tempfile.mktemp(suffix=".json"))
        assert not path.exists()
        s = Settings(config_path=path)
        assert s.camera_width == 640

    def test_as_dict_returns_copy(self):
        s, _ = make_settings()
        d = s.as_dict()
        d["camera_index"] = 999   # mutate the copy
        assert s.camera_index == 0  # original unchanged


# ---------------------------------------------------------------------------
# Reset tests
# ---------------------------------------------------------------------------

class TestReset:
    def test_reset_to_defaults(self):
        s, _ = make_settings()
        s.set("camera_index", 3)
        s.set("show_fps", False)
        s.reset_to_defaults()
        assert s.camera_index == DEFAULTS["camera_index"]
        assert s.show_fps == DEFAULTS["show_fps"]

    def test_reset_does_not_affect_saved_file(self):
        """reset_to_defaults() is in-memory only; file is unchanged until save()."""
        s, path = make_settings()
        s.set("camera_index", 2)
        s.save()
        s.reset_to_defaults()
        # Reload from file — should still have the saved value
        s2 = Settings(config_path=path)
        assert s2.camera_index == 2
        path.unlink()
