#!/usr/bin/env python3
"""
scripts/download_models.py
==========================
Downloads the MediaPipe model bundles required by EYORA into assets/models/.

Run once after cloning:
    python scripts/download_models.py

Re-running is safe — existing files are skipped unless --force is passed.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = [
    {
        "name": "face_landmarker",
        "url": (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        ),
        "dest": "assets/models/face_landmarker.task",
        "description": "MediaPipe Face Landmarker (float16) — 478-point facial landmarks + iris",
    },
]

ROOT = Path(__file__).parent.parent


def download(url: str, dest: Path, force: bool = False) -> bool:
    """
    Download *url* to *dest*.  Skip if already present (unless *force*).

    Returns True if the file was downloaded, False if skipped.
    """
    if dest.exists() and not force:
        size = dest.stat().st_size
        print(f"  [skip]  {dest.name}  ({size / 1_048_576:.1f} MB, already exists)")
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [fetch] {dest.name}  ← {url}")

    def _progress(block_num: int, block_size: int, total: int) -> None:
        downloaded = block_num * block_size
        if total > 0:
            pct = min(100, downloaded * 100 // total)
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
            print(f"\r         [{bar}] {pct:3d}%  ({downloaded / 1_048_576:.1f}/{total / 1_048_576:.1f} MB)",
                  end="", flush=True)

    try:
        urllib.request.urlretrieve(url, dest, reporthook=_progress)
        print()  # newline after progress bar
        size = dest.stat().st_size
        print(f"  [done]  {dest.name}  ({size / 1_048_576:.1f} MB)")
        return True
    except Exception as exc:
        print(f"\n  [error] Failed to download {dest.name}: {exc}", file=sys.stderr)
        if dest.exists():
            dest.unlink()
        return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download EYORA model files into assets/models/."
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Re-download even if the file already exists."
    )
    args = parser.parse_args()

    print("EYORA — Downloading model files\n")
    errors = 0

    for model in MODELS:
        print(f"{model['description']}")
        dest = ROOT / model["dest"]
        ok = download(model["url"], dest, force=args.force)
        if ok is False and not dest.exists():
            errors += 1
        print()

    if errors:
        print(f"{errors} download(s) failed.  Check your internet connection.",
              file=sys.stderr)
        return 1

    print("All models ready.  You can now run:  python run.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
