"""Shared helpers for the H1-H4 verification experiment scripts.

This is NOT an experiment task file. It only centralises:
- config loading (configs/heat_verification.json, pre-registered thresholds);
- output paths (results/, results/figures/);
- the CSV metadata stamp (case_id, code version, UTC run time);
- the matplotlib setup and the adjacent-order helper.

Each experiment task lives in its own script: run_H1.py ... run_H4.py.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(sys.executable).parent.parent.parent))

CFG = json.loads((ROOT / "configs" / "heat_verification.json").read_text(encoding="utf-8"))
CODE_VERSION = CFG["code_version"]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
SCHEMES = ["FTCS", "BE", "CN"]


def ensure_dirs():
    RESULTS.mkdir(exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)


def setup_plot():
    try:
        from daimon_runtime import setup_plot as _sp
        _sp()
    except Exception:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def meta(case_id, **kw):
    """Standard CSV row header: config id, code version, run timestamp."""
    row = {"case_id": case_id, "code_version": CODE_VERSION,
           "run_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    row.update(kw)
    return row


def adjacent_orders(xs, es):
    """Observed order p = log2(E_coarse / E_fine) between consecutive rows."""
    return [float("nan")] + [float(np.log2(es[i - 1] / es[i]))
                             for i in range(1, len(es))]
