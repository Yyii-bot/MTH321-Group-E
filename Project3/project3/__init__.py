"""Unified Project 3 CLI package (`python -m project3 [all|heat|burgers|extensions|test|compare]`)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

__version__ = "3.0.0"
