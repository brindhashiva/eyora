"""
eyora.app
=========
EYORA main application — Phase 2.

Pipeline per frame:
    webcam → face detection → gaze estimation → screen mapping
           → cursor smoothing → cursor movement → blink detection → click

Features
--------
Phase 1
• Real-time webcam preview (mirrored, selfie view)
• Face detection status indicator, iris/eye-contour overlays
• Live FPS counter
• Graceful shutdown (q / ESC / window close)

Phase 2 (new)
• Eye gaze → cursor movement (live, no calibration required)
• One Euro filter cursor smoothing (configurable via settings)
• Blink-based left click (dual-channel EAR + blendshape)
• Intentional long-blink (> 300ms) toggles tracking on/off
• Toggle tracking: keyboard 't'
• Calibration: keyboard 'c' (simple 1-point centre calibration hint)
• Safety failsafe: cursor moved to top-left corner pauses tracking

Run with:
    python run.py              (default camera)
    python run.py --camera 1   (alternative camera)
    python run.py --no-mouse   (preview only, no cursor control)
    python run.py --verbose
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from typing import Optional

import cv2
import numpy as np

from eyora.camera import Camera, CameraError
from eyora.config import Settings
from eyora.control.mouse import MouseButton, MouseController
from eyora.detection import (
    FaceDetector,
    draw_face_landmarks,
    draw_status_overlay,
)
from eyora.tracking.blink import BlinkDetector
from eyora.tracking.calibration import GazeScreenMapper
from eyora.tracking.gaze import GazeEstimator
from eyora.tracking.smoothing import OneEuroFilter

logger = logging.getLogger("eyora.app")

WINDOW_TITLE = "EYORA — Eye-Oriented Responsive Access  |  q:quit  t:toggle  c:calibrate"


# ---------------------------------------------------------------------------
# FPS meter
# ---------------------------------------------------------------------------

class FPSMeter:
    """Rolling FPS counter — averages over last N frames."""

    def __init__(self, window: int = 30) -> None:
        self._window = window
        self._timestamps: list[float] = []

    def tick(self) -> float:
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) > self._window:
            self._timestamps.pop(0)
        if len(self._timestamps) < 2:
            return 0.0
        span = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / max(span, 1e-6)


# ---------------------------------------------------------------------------
# Phase 2 HUD overlay helpers
# ---------------------------------------------------------------------------

def _draw_phase2_overlay(
    frame: np.ndarray,
    gaze_x: float,
    gaze_y: float,
    blink_left: bool,
    blink_right: bool,
    mouse_enabled: bool,
    tracking_enabled: bool,
) -> np.ndarray:
    """Draw gaze crosshair and blink indicators on the preview frame."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Gaze crosshair on the preview (gaze_x/y in [0,1])
    if tracking_enabled:
        cx = int(gaze_x * w)
        cy = int(gaze_y * h)
        color = (0, 220, 255)
        cv2.line(frame, (cx - 15, cy), (cx + 15, cy), color, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - 15), (cx, cy + 15), color, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 5, color, 1, cv2.LINE_AA)

    # Blink indicators bottom-centre
    left_col  = (0, 220, 60) if not blink_left  else (0, 60, 220)
    right_col = (0, 220, 60) if not blink_right else (0, 60, 220)
    cv2.putText(frame, "L", (w // 2 - 30, h - 10), font, 0.6,
                left_col, 2, cv2.LINE_AA)
    cv2.putText(frame, "R", (w // 2 + 15, h - 10), font, 0.6,
                right_col, 2, cv2.LINE_AA)

    # Mouse status badge
    if mouse_enabled:
        badge  = "MOUSE: ON"
        bcol   = (0, 180, 60)
    else:
        badge  = "MOUSE: OFF"
        bcol   = (60, 60, 180)
    cv2.putText(frame, badge, (w - 120, h - 10), font, 0.45,
                bcol, 1, cv2.LINE_AA)

    return frame


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class EyoraApp:
    """
    Phase 2 main application.

    Wires Camera + FaceDetector + GazeEstimator + OneEuroFilter +
    GazeScreenMapper + BlinkDetector + MouseController together.
    """

    def __init__(
        self,
        settings: Settings,
        camera_index: Optional[int] = None,
        mouse_enabled: bool = True,
    ) -> None:
        self.settings = settings
        self._mouse_enabled = mouse_enabled
        idx = camera_index if camera_index is not None else settings.camera_index

        # Phase 1 components
        self.camera = Camera(
            index=idx,
            width=settings.camera_width,
            height=settings.camera_height,
            fps=settings.camera_fps,
            mirror=settings.camera_mirror,
        )
        self.detector = FaceDetector(
            detection_confidence=settings.detection_confidence,
            tracking_confidence=settings.tracking_confidence,
        )

        # Phase 2 components
        self.gaze_estimator   = GazeEstimator()
        self.smoother         = OneEuroFilter(
            freq=settings.camera_fps,
            min_cutoff=1.0,
            beta=0.007,
        )
        self.gaze_mapper      = GazeScreenMapper(sensitivity=settings.get("cursor_sensitivity", 1.0))
        self.blink_detector   = BlinkDetector(
            ear_threshold=settings.get("blink_threshold", 0.22),
            min_frames=settings.get("blink_frames", 2),
            long_blink_ms=300.0,   # intentional blink = tracking toggle
        )
        self.mouse = MouseController() if mouse_enabled else None

        self.fps_meter = FPSMeter()
        self._running = False
        self._tracking_enabled = settings.tracking_enabled
        self._face_lost_frames = 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _open_all(self) -> bool:
        try:
            self.camera.open()
        except CameraError as exc:
            print(f"\n[ERROR] {exc}", file=sys.stderr)
            _print_camera_help()
            return False

        try:
            self.detector.open()
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"\n[ERROR] {exc}", file=sys.stderr)
            self.camera.release()
            return False

        # Load saved calibration if present
        loaded = self.gaze_mapper.load()
        if loaded:
            print("Calibration loaded from disk.")
        else:
            print("No saved calibration — using default gaze mapping.")
            print("Press 'c' in the preview window to run a quick calibration.")

        if self.mouse is not None:
            try:
                self.mouse.open()
                print(f"Mouse control active. Screen: {self.mouse.screen_size}")
                # Sync mapper screen size with actual display
                sw, sh = self.mouse.screen_size
                self.gaze_mapper = GazeScreenMapper(
                    screen_width=sw,
                    screen_height=sh,
                    sensitivity=self.settings.get("cursor_sensitivity", 1.0),
                )
                # Reload calibration with correct screen size
                self.gaze_mapper.load()
            except Exception as exc:
                print(f"[WARN] Mouse control unavailable: {exc}", file=sys.stderr)
                print("       Running in preview-only mode.", file=sys.stderr)
                self.mouse = None

        return True

    def _close_all(self) -> None:
        self._running = False
        if self.mouse is not None:
            self.mouse.close()
        self.detector.close()
        self.camera.release()
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> int:
        if not self._open_all():
            return 1

        label = f"EYORA — camera {self.camera.index} " \
                f"({self.camera.actual_width}x{self.camera.actual_height})"
        print(f"{label}. Press 'q'/ESC to quit, 't' toggle tracking, 'c' calibrate.")

        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
        self._running = True
        consecutive_errors = 0

        try:
            while self._running:
                # --- 1. Capture ---
                try:
                    frame = self.camera.read()
                    consecutive_errors = 0
                except CameraError as exc:
                    consecutive_errors += 1
                    if consecutive_errors >= 30:
                        print(f"\n[ERROR] Camera stream lost: {exc}", file=sys.stderr)
                        break
                    time.sleep(0.05)
                    continue

                # --- 2. Detect ---
                try:
                    det_result = self.detector.process(frame)
                except RuntimeError as exc:
                    print(f"\n[ERROR] Detection failed: {exc}", file=sys.stderr)
                    break

                fps = self.fps_meter.tick()

                # --- 3. Gaze estimation + cursor control ---
                gaze_x, gaze_y = 0.5, 0.5
                blink_left = blink_right = False

                if det_result.detected and self._tracking_enabled:
                    # Reset smoother if face was lost for several frames
                    if self._face_lost_frames > 5:
                        self.smoother.reset()
                        self.blink_detector.reset()
                    self._face_lost_frames = 0

                    # Gaze
                    gaze = self.gaze_estimator.estimate(det_result)
                    if gaze.valid:
                        gaze_x = gaze.gaze_x
                        gaze_y = gaze.gaze_y

                        # Smooth in normalised space
                        sg_x, sg_y = self.smoother.filter(gaze_x, gaze_y)

                        # Map to screen
                        px, py = self.gaze_mapper.map(sg_x, sg_y)

                        # Move cursor
                        if self.mouse is not None:
                            self.mouse.move_to(px, py)
                            # Re-enable if failsafe auto-paused
                            if self.mouse.paused:
                                self._tracking_enabled = False
                                print("\n[WARN] Failsafe triggered — tracking paused.")

                    # Blink detection
                    blink_res = self.blink_detector.process(det_result)
                    blink_left  = blink_res.left_closed
                    blink_right = blink_res.right_closed

                    if blink_res.blink_event is not None:
                        ev = blink_res.blink_event
                        if ev.intentional:
                            # Long blink → toggle tracking
                            self._tracking_enabled = not self._tracking_enabled
                            state = "ON" if self._tracking_enabled else "OFF"
                            print(f"\nLong blink detected — tracking {state}.")
                            self.settings.set("tracking_enabled", self._tracking_enabled)
                        else:
                            # Normal blink → left click
                            if self.mouse is not None:
                                clicked = self.mouse.click(MouseButton.LEFT)
                                if clicked:
                                    logger.debug("Blink click at %s", self.mouse.get_position())
                else:
                    self._face_lost_frames += 1

                # --- 4. Render ---
                if self.settings.show_landmarks:
                    frame = draw_face_landmarks(
                        frame, det_result,
                        draw_mesh=False,
                        draw_contours=True,
                        draw_irises=True,
                    )

                frame = draw_status_overlay(
                    frame, det_result,
                    fps=fps if self.settings.show_fps else 0.0,
                    tracking_enabled=self._tracking_enabled,
                )

                frame = _draw_phase2_overlay(
                    frame, gaze_x, gaze_y,
                    blink_left, blink_right,
                    mouse_enabled=(self.mouse is not None),
                    tracking_enabled=self._tracking_enabled,
                )

                cv2.imshow(WINDOW_TITLE, frame)

                # --- 5. Keyboard input ---
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    self._running = False
                    print("\nShutdown requested by user.")

                elif key == ord('t'):
                    self._tracking_enabled = not self._tracking_enabled
                    state = "ON" if self._tracking_enabled else "OFF"
                    self.settings.set("tracking_enabled", self._tracking_enabled)
                    print(f"\nTracking toggled: {state}")
                    if self.mouse is not None and not self.mouse.paused:
                        if not self._tracking_enabled:
                            self.mouse.pause()
                        else:
                            self.mouse.resume()

                elif key == ord('c'):
                    self._run_quick_calibration()

                # Window closed via X button
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    self._running = False

        except KeyboardInterrupt:
            print("\nInterrupted — shutting down.")
        finally:
            self._close_all()
            print("EYORA shut down cleanly.")

        return 0

    # ------------------------------------------------------------------
    # Quick 1-point calibration (centre-only, fast to run)
    # ------------------------------------------------------------------

    def _run_quick_calibration(self) -> None:
        """
        Simple runtime calibration: user looks at screen centre for 2s.
        Updates the mapper's default gaze range from live samples.
        """
        print("\nCalibration: look at the centre of your screen. Collecting 60 samples...")
        samples: list[tuple[float, float]] = []
        t0 = time.monotonic()

        while time.monotonic() - t0 < 2.0:
            try:
                frame = self.camera.read()
                det = self.detector.process(frame)
            except (CameraError, RuntimeError):
                continue

            if det.detected:
                gaze = self.gaze_estimator.estimate(det)
                if gaze.valid:
                    samples.append((gaze.gaze_x, gaze.gaze_y))

            # Show waiting frame
            info = f"Calibrating... ({len(samples)} samples)"
            cv2.putText(frame, info, (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 220, 0), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW_TITLE, frame)
            cv2.waitKey(1)

        if len(samples) < 10:
            print("Calibration failed: not enough samples (is your face visible?)")
            return

        mean_x = float(np.mean([s[0] for s in samples]))
        mean_y = float(np.mean([s[1] for s in samples]))

        # Set the centre of the gaze range to the measured centre
        span_x = 0.2  # typical gaze range ±0.1 around centre
        span_y = 0.15
        self.gaze_mapper._gaze_x_min = mean_x - span_x
        self.gaze_mapper._gaze_x_max = mean_x + span_x
        self.gaze_mapper._gaze_y_min = mean_y - span_y
        self.gaze_mapper._gaze_y_max = mean_y + span_y
        self.smoother.reset()

        print(f"Quick calibration done. Gaze centre: ({mean_x:.3f}, {mean_y:.3f})")
        print("Tip: for full 5-point calibration, run:  python -m eyora.calibrate")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_camera_help() -> None:
    cams = Camera.list_available_cameras()
    if cams:
        print(f"\nDetected cameras: {cams}", file=sys.stderr)
        print(f"Try: python run.py --camera {cams[0]}", file=sys.stderr)
    else:
        print("\nNo cameras found. Check connection and /dev/video* permissions.",
              file=sys.stderr)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        prog="eyora",
        description="EYORA — Eye-Oriented Responsive Access",
    )
    parser.add_argument("--camera", type=int, default=None,
                        help="Camera device index (default from settings).")
    parser.add_argument("--no-mouse", action="store_true",
                        help="Disable cursor control (preview only).")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="Enable debug logging.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s  %(name)-22s  %(levelname)-7s  %(message)s",
    )

    # Ensure XAUTHORITY is set for headless/subprocess contexts
    if "XAUTHORITY" not in os.environ:
        xauth = f"/run/user/{os.getuid()}/.mutter-Xwaylandauth.YZ5OZ3"
        if os.path.exists(xauth):
            os.environ["XAUTHORITY"] = xauth

    settings = Settings()
    app = EyoraApp(
        settings,
        camera_index=args.camera,
        mouse_enabled=not args.no_mouse,
    )
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
