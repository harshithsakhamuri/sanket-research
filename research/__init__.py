"""Reproducible research pipeline for the SANKET paper (run: ``make research``)."""
import os
import sys
from pathlib import Path

_BACKEND = str(Path(__file__).resolve().parents[1] / "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)
# Child processes (joblib/loky workers) inherit the environment, not sys.path.
_pp = os.environ.get("PYTHONPATH", "")
if _BACKEND not in _pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = _BACKEND + (os.pathsep + _pp if _pp else "")
os.environ.setdefault("TQDM_DISABLE", "1")
