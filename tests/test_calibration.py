"""
tests/test_calibration.py
=========================
Tests for eyora.tracking.calibration.
No camera or display required.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from eyora.tracking.calibration import (
    CalibrationPoint,
    CalibrationSession,
    CalibrationState,
    GazeScreenMapper,
)


# ---------------------------------------------------------------------------
# GazeScreenMapper — default mapping
# ---------------------------------------------------------------------------

class TestDefaultMapping:
    def test_construction_not_calibrated(self):
        m = GazeScreenMapper(1920, 1080)
        assert not m.is_calibrated

    def test_centre_gaze_maps_near_centre(self):
        m = GazeScreenMapper(1920, 1080, margin=0.0)
        px, py = m.map(0.5, 0.5)
        assert 800 < px < 1120
        assert 400 < py < 680

    def test_clamping_applied(self):
        m = GazeScreenMapper(1920, 1080, margin=0.05)
        px, py = m.map(99.0, 99.0)   # extreme values
        assert px <= 1920
        assert py <= 1080
        assert px >= 0
        assert py >= 0

    def test_sensitivity_scales_from_centre(self):
        m1 = GazeScreenMapper(1920, 1080, margin=0.0, sensitivity=1.0)
        m2 = GazeScreenMapper(1920, 1080, margin=0.0, sensitivity=2.0)
        # Use a gaze value that maps clearly away from centre without hitting clamp
        px1, py1 = m1.map(0.6, 0.6)
        px2, py2 = m2.map(0.6, 0.6)
        cx, cy = 960, 540
        # Sensitivity 2 should double the distance from centre
        assert abs(px2 - cx) > abs(px1 - cx)
        assert abs(py2 - cy) > abs(py1 - cy)


# ---------------------------------------------------------------------------
# GazeScreenMapper — affine fitting
# ---------------------------------------------------------------------------

class TestAffineFit:
    @staticmethod
    def _symmetric_points():
        gaze   = [(0.3,0.3),(0.7,0.3),(0.3,0.7),(0.7,0.7),(0.5,0.5)]
        screen = [(192,108),(1728,108),(192,972),(1728,972),(960,540)]
        return gaze, screen

    def test_fit_returns_true(self):
        m = GazeScreenMapper(1920, 1080)
        g, s = self._symmetric_points()
        assert m.fit_affine(g, s)

    def test_is_calibrated_after_fit(self):
        m = GazeScreenMapper(1920, 1080)
        g, s = self._symmetric_points()
        m.fit_affine(g, s)
        assert m.is_calibrated

    def test_mapping_accuracy(self):
        m = GazeScreenMapper(1920, 1080, margin=0.0)
        g, s = self._symmetric_points()
        m.fit_affine(g, s)
        for (gx, gy), (sx, sy) in zip(g, s):
            px, py = m.map(gx, gy)
            err = np.hypot(px - sx, py - sy)
            assert err < 25, f"Residual {err:.1f}px too large for ({gx},{gy})"

    def test_fit_needs_at_least_4_points(self):
        m = GazeScreenMapper(1920, 1080)
        assert not m.fit_affine([(0.3,0.3),(0.7,0.3),(0.5,0.5)],
                                 [(192,108),(1728,108),(960,540)])

    def test_mismatched_lengths_fail(self):
        m = GazeScreenMapper(1920, 1080)
        assert not m.fit_affine([(0.3,0.3),(0.7,0.3)],
                                 [(192,108),(1728,108),(960,540)])

    def test_reset_clears_calibration(self):
        m = GazeScreenMapper(1920, 1080)
        g, s = self._symmetric_points()
        m.fit_affine(g, s)
        m.reset_calibration()
        assert not m.is_calibrated


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_save_creates_file(self):
        m = GazeScreenMapper(1920, 1080)
        g, s = [(0.3,0.3),(0.7,0.3),(0.3,0.7),(0.7,0.7)], \
               [(192,108),(1728,108),(192,972),(1728,972)]
        m.fit_affine(g, s)
        tmp = Path(tempfile.mktemp(suffix=".json"))
        m.save(tmp)
        assert tmp.exists()
        tmp.unlink()

    def test_load_restores_calibration(self):
        m = GazeScreenMapper(1920, 1080)
        g, s = [(0.3,0.3),(0.7,0.3),(0.3,0.7),(0.7,0.7)], \
               [(192,108),(1728,108),(192,972),(1728,972)]
        m.fit_affine(g, s)
        tmp = Path(tempfile.mktemp(suffix=".json"))
        m.save(tmp)

        m2 = GazeScreenMapper(1920, 1080)
        assert m2.load(tmp)
        assert m2.is_calibrated

        # Same output
        p1 = m.map(0.5, 0.5)
        p2 = m2.map(0.5, 0.5)
        assert abs(p1[0] - p2[0]) < 2
        tmp.unlink()

    def test_load_missing_file_returns_false(self):
        m = GazeScreenMapper(1920, 1080)
        assert not m.load(Path("/nonexistent/path.json"))

    def test_load_invalid_json_returns_false(self):
        tmp = Path(tempfile.mktemp(suffix=".json"))
        tmp.write_text("not json")
        m = GazeScreenMapper(1920, 1080)
        assert not m.load(tmp)
        tmp.unlink()

    def test_save_without_calibration_does_not_crash(self):
        m = GazeScreenMapper(1920, 1080)
        tmp = Path(tempfile.mktemp(suffix=".json"))
        m.save(tmp)   # should not raise
        assert not tmp.exists()


# ---------------------------------------------------------------------------
# CalibrationSession
# ---------------------------------------------------------------------------

class TestCalibrationSession:
    def test_initial_state_idle(self):
        sess = CalibrationSession(1920, 1080)
        assert sess.state == CalibrationState.IDLE

    def test_start_sets_collecting(self):
        sess = CalibrationSession(1920, 1080)
        sess.start()
        assert sess.state == CalibrationState.COLLECTING

    def test_has_5_points(self):
        sess = CalibrationSession(1920, 1080)
        sess.start()
        assert sess.progress == (0, 5)

    def test_current_point_first(self):
        sess = CalibrationSession(1920, 1080)
        sess.start()
        pt = sess.current_point
        assert pt is not None
        assert pt.name == "centre"

    def test_add_sample_accumulates(self):
        sess = CalibrationSession(1920, 1080)
        sess.start()
        for _ in range(10):
            sess.add_sample(0.5, 0.5)
        assert len(sess.current_point.gaze_samples) == 10

    def test_point_complete_after_30_samples(self):
        sess = CalibrationSession(1920, 1080)
        sess.start()
        for _ in range(30):
            sess.add_sample(0.5, 0.5)
        assert sess.point_complete

    def test_full_session_builds_mapper(self):
        sess = CalibrationSession(1920, 1080)
        sess.start()
        targets = [(0.5,0.5),(0.3,0.3),(0.7,0.3),(0.3,0.7),(0.7,0.7)]
        for gx, gy in targets:
            for _ in range(30):
                sess.add_sample(gx, gy)
            sess.advance()
        assert sess.state == CalibrationState.DONE
        mapper = sess.build_mapper()
        assert mapper is not None
        assert mapper.is_calibrated

    def test_add_sample_no_op_before_start(self):
        sess = CalibrationSession(1920, 1080)
        sess.add_sample(0.5, 0.5)   # should not raise

    def test_build_mapper_fails_if_not_done(self):
        sess = CalibrationSession(1920, 1080)
        sess.start()
        assert sess.build_mapper() is None
