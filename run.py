#!/usr/bin/env python3
"""
Top-level launcher for EYORA.

Usage:
    python run.py
    python run.py --camera 1
    python run.py --verbose
"""
import sys
from eyora.app import main

if __name__ == "__main__":
    sys.exit(main())
