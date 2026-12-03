"""Fair timing protocol shared by H4 (heat) and B5 (Burgers).

Rules (per team checklist):
- same machine, same float64 dtype, same thread count, same code version;
- warmup first, then >= 7 interleaved repetitions of the compared methods;
- if a single run is too short, accumulate a fixed batch to >= 0.1 s and
  divide by the batch size;
- timed region: solver initialisation, one implicit factorisation and its
  reuse, boundary updates, time marching, and required snapshots only.
  Reference solutions, plotting, auditing and file I/O are excluded;
- environment info, all raw times, median and IQR are recorded.
"""

from __future__ import annotations

import platform
import time
from statistics import median

import numpy as np


def environment_info() -> dict:
    import scipy
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "dtype": "float64",
    }


def _time_once(fn, min_batch: float = 0.1) -> float:
    """Time fn(); if a single run is shorter than min_batch, batch it."""
    t0 = time.perf_counter()
    fn()
    dt1 = time.perf_counter() - t0
    if dt1 >= min_batch:
        return dt1
    batch = max(2, int(np.ceil(min_batch / max(dt1, 1e-12))))
    t0 = time.perf_counter()
    for _ in range(batch):
        fn()
    return (time.perf_counter() - t0) / batch


def fair_time(methods: dict, reps: int = 7, warmup: int = 2,
              min_batch: float = 0.1) -> dict:
    """Interleaved fair timing. methods: {name: callable}.

    Runs round-robin so drift affects every method equally. Returns
    {name: {"raw": [...], "median": ..., "iqr": ...}} plus environment info.
    """
    for fn in methods.values():
        for _ in range(warmup):
            fn()
    raw = {name: [] for name in methods}
    for _ in range(reps):
        for name, fn in methods.items():
            raw[name].append(_time_once(fn, min_batch))
    out = {}
    for name, ts in raw.items():
        q1, q3 = np.percentile(ts, [25, 75])
        out[name] = {"raw": ts, "median": median(ts), "iqr": float(q3 - q1)}
    out["environment"] = environment_info()
    out["reps"] = reps
    return out
