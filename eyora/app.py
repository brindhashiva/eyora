"""
eyora.app
=========
EYORA preview application — Phase 1.

Runs the core pipeline:
    webcam → face detection (MediaPipe) → annotated preview window

Features
--------
• Real-time webcam preview (mirrored, selfie view)
• Face detection status indicator (DETECTED / NOT FOUND)
• Iris and eye-contour overlays
• Live FPS counter
• Graceful shutdown (q / ESC / window close)
• Camera and model error handling with clear console messages

Run with:
    python -m eyora.app          (from the project root, venv activated)
    # or
    python -m eyora.app --camera 1     (select a different camera)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Optional

import cv2

from eyora.camera import Camera, CameraError
from eyora.config import Settings
from eyora.detection import (
    FaceDetector,
    draw_face_landmarks,
    draw_status_overlay,
)

logger = logging.getLogger("eyora.app")

WINDOW_TITLE = "EYORA — Eye-Oriented Responsive Access  |  q: quit"


# ---------------------------------------------------------------------------
# FPS meter
# ---------------------------------------------------------------------------

class FPSMeter:
    """
    Rolling FPS counter.

    Averages frame intervals over the last N frames to give a smooth
    readout instead of a jittery per-frame number.
    """

    def __init__(self, window: int = 30) -> None:
        self._window = window
        self._timestamps: list[float] = []
        self._last: Optional[float] = None

    def tick(self) -> float:
        """Record a frame; return the current smoothed FPS value."""
        now = time.perf_counter()
        self._timestamps.append(now)
        if len(self._timestamps) > self._window:
            self._timestamps.pop(0)

        if len(self._timestamps) < 2:
            return 0.0

        span = self._timestamps[-1] - self._timestamps[0]
        if span <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / span


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

class PreviewApp:
    """
    Phase 1 preview application.

    Wires Camera + FaceDetector together and runs the main loop,
    rendering an annotated OpenCV window.
    """

    def __init__(self, settings: Settings, camera_index: Optional[int] = None) -> None:
        self.settings = settings
        idx = camera_index if camera_index is not None else settings.camera_index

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
        self.fps_meter = FPSMeter()
        self._running = False

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> int:
        """
        Run the preview loop until the user quits.

        Returns
        -------
        int
            Process exit code (0 = clean exit, 1 = error).
        """
        # --- Open camera with friendly error handling ---
        try:
            self.camera.open()
        except CameraError as exc:
            print(f"\n[ERROR] {exc}", file=sys.stderr)
            self._print_camera_help()
            return 1

        # --- Open detector with friendly error handling ---
        try:
            self.detector.open()
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"\n[ERROR] {exc}", file=sys.stderr)
            self.camera.release()
            return 1

        print(f"EYORA running — camera {self.camera.index} "
              f"({self.camera.actual_width}x{self.camera.actual_height}). "
              "Press 'q' or ESC to quit.")

        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
        self._running = True
        consecutive_read_errors = 0

        try:
            while self._running:
                # ---------------------------------------------------------
                # 1. Capture
                # ---------------------------------------------------------
                try:
                    frame = self.camera.read()
                    consecutive_read_errors = 0
                except CameraError as exc:
                    consecutive_read_errors += 1
                    if consecutive_read_errors >= 30:
                        print(f"\n[ERROR] Camera stream lost: {exc}",
                              file=sys.stderr)
                        break
                    time.sleep(0.05)
                    continue

                # ---------------------------------------------------------
                # 2. Detect
                # ---------------------------------------------------------
                try:
                    result = self.detector.process(frame)
                except RuntimeError as exc:
                    print(f"\n[ERROR] Detection failed: {exc}", file=sys.stderr)
                    break

                # ---------------------------------------------------------
                # 3. Render
                # ---------------------------------------------------------
                fps = self.fps_meter.tick()

                if self.settings.show_landmarks:
                    frame = draw_face_landmarks(
                        frame, result,
                        draw_mesh=False,      # full tessellation is heavy
                        draw_contours=True,
                        draw_irises=True,
                    )

                frame = draw_status_overlay(
                    frame, result,
                    fps=fps if self.settings.show_fps else 0.0,
                    tracking_enabled=self.settings.tracking_enabled,
                )

                cv2.imshow(WINDOW_TITLE, frame)

                # ---------------------------------------------------------
                # 4. Handle input
                # ---------------------------------------------------------
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):            # q or ESC
                    self._running = False
                    print("\nShutdown requested by user.")

                # Window closed via the X button
                if cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                    self._running = False

        except KeyboardInterrupt:
            print("\nInterrupted (Ctrl+C) — shutting down.")
        finally:
            self.shutdown()
        return 0

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        """Release all resources: camera, detector, GUI windows."""
        self._running = False
        self.detector.close()
        self.camera.release()
        cv2.destroyAllWindows()
        print("EYORA shut down cleanly.")

    @staticmethod
    def _print_camera_help() -> None:
        cams = Camera.list_available_cameras()
        if cams:
            print(f"\nDetected working cameras at indices: {cams}",
                  file=sys.stderr)
            print("Tip: try another one with:  python -m eyora.app --camera "
                  f"{cams[0] if len(cams) > 1 else cams[0]}", file=sys.stderr)
        else:
            print("\nNo cameras detected. Check that:", file=sys.stderr)
            print("  • A webcam is connected", file=sys.stderr)
            print("  • No other app is using it (Zoom, browser, etc.)",
                  file=sys.stderr)
            print("  • On Linux, check permissions:  ls -l /dev/video*",
                  file=sys.stderr)
            print("  • Try:  sudo usermod -aG video $USER  then re-login",
                  file=sys.stderr)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        prog="eyora",
        description="EYORA — Eye-Oriented Responsive Access (Phase 1 preview)",
    )
    parser.add_argument(
        "--camera", type=int, default=None,
        help="Camera device index (default: from settings, usually 0).",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable debug logging.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s  %(name)-18s  %(levelname)-7s  %(message)s",
    )

    settings = Settings()
    app = PreviewApp(settings, camera_index=args.camera)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
