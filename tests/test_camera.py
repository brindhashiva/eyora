"""
tests/test_camera.py
====================
Unit tests for eyora.camera.

Two suites:
  1. Offline tests — constructor, error paths, no camera access needed.
  2. Optional live tests — skipped automatically when no webcam is present
     (common in CI containers).
"""

import pytest

from eyora.camera import Camera, CameraError


# ---------------------------------------------------------------------------
# Offline tests (no hardware needed)
# ---------------------------------------------------------------------------

class TestCameraOffline:
    def test_constructor_defaults(self):
        cam = Camera()
        assert cam.index == 0
        assert cam.width == 640
        assert cam.height == 480
        assert cam.fps == 30
        assert cam.mirror is True

    def test_constructor_custom(self):
        cam = Camera(index=1, width=1280, height=720, fps=60, mirror=False)
        assert cam.index == 1
        assert cam.width == 1280
        assert cam.height == 720
        assert cam.fps == 60
        assert cam.mirror is False

    def test_is_open_before_open(self):
        cam = Camera()
        assert cam.is_open is False

    def test_read_before_open_raises(self):
        cam = Camera()
        with pytest.raises(CameraError, match="not open"):
            cam.read()

    def test_open_invalid_index_raises(self):
        cam = Camera(index=99)
        with pytest.raises(CameraError, match="index 99"):
            cam.open()

    def test_release_without_open_is_safe(self):
        cam = Camera()
        cam.release()   # must not raise
        assert cam.is_open is False

    def test_double_release_is_safe(self):
        cam = Camera(index=0)
        try:
            cam.open()
        except CameraError:
            pytest.skip("No camera at index 0")
        cam.release()
        cam.release()
        assert cam.is_open is False

    def test_actual_size_before_open_is_zero(self):
        cam = Camera()
        assert cam.actual_width == 0
        assert cam.actual_height == 0

    def test_error_message_is_helpful(self):
        cam = Camera(index=99)
        with pytest.raises(CameraError) as excinfo:
            cam.open()
        message = str(excinfo.value)
        assert "index 99" in message
        assert "connected" in message  # guidance present


# ---------------------------------------------------------------------------
# Live tests (auto-skipped when no webcam)
# ---------------------------------------------------------------------------

def webcam_available(index: int = 0) -> bool:
    try:
        cam = Camera(index=index)
        cam.open()
        cam.release()
        return True
    except CameraError:
        return False


@pytest.mark.skipif(not webcam_available(0), reason="No webcam at index 0")
class TestCameraLive:
    def test_open_close(self):
        with Camera(index=0) as cam:
            assert cam.is_open is True
            assert cam.actual_width > 0
            assert cam.actual_height > 0
        assert cam.is_open is False

    def test_read_returns_valid_frame(self):
        with Camera(index=0) as cam:
            frame = cam.read()
            assert frame is not None
            assert frame.ndim == 3
            assert frame.shape[2] == 3       # BGR
            assert frame.shape[0] > 0
            assert frame.shape[1] > 0
            assert frame.dtype == 'uint8'

    def test_consecutive_reads(self):
        with Camera(index=0) as cam:
            for _ in range(5):
                frame = cam.read()
                assert frame is not None
