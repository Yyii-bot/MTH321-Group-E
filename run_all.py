"""One-command reproduction entry for the heat-equation verification suite.

This file is ONLY a dispatcher — each experiment task lives in its own
script under experiments/ (run_H1.py ... run_H4.py), each documented with
its purpose, config, reference object, acceptance criteria and outputs.

Usage:
    python run_all.py all          # run H1, H2a, H2b, H3a, H3b, H4
    python run_all.py h1 h3b       # run selected experiments
    python experiments/run_H1.py   # run a single task standalone

All raw results land in results/ as CSV, figures in results/figures/.
Every CSV records the config id, actual dt/r, code version and run status.

Verification lead: Rong Yin (Role 5, Testing & Validation).
Acceptance thresholds were fixed BEFORE seeing any results (pre-registered
in configs/heat_verification.json); no tuning after seeing answers.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))

import run_H1
import run_H2a
import run_H2b
import run_H3a
import run_H3b
import run_H4
import run_H4_backend
import run_B1
import run_B2
import run_B3
import run_B4
import run_B5

EXPERIMENTS = {"h1": run_H1.run, "h2a": run_H2a.run, "h2b": run_H2b.run,
               "h3a": run_H3a.run, "h3b": run_H3b.run, "h4": run_H4.run,
               "h4b": run_H4_backend.run,
               "b1": run_B1.run, "b2": run_B2.run, "b3": run_B3.run,
               "b4": run_B4.run, "b5": run_B5.run}

if __name__ == "__main__":
    todo = list(EXPERIMENTS) if (len(sys.argv) < 2 or sys.argv[1] == "all") \
        else [a.lower() for a in sys.argv[1:]]
    for name in todo:
        EXPERIMENTS[name]()
    print("ALL REQUESTED EXPERIMENTS FINISHED")
