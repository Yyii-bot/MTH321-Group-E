"""Optional comparison with external course reference & failure-case scripts."""
import argparse
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

import heat_equation_skeleton as ours


def load_course(folder: Path, stem: str):
    path = folder / (stem + ".py")
    spec = importlib.util.spec_from_file_location("course_" + stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def crosscheck(folder: Path, destination: Path):
    reference = load_course(folder, "heat_equation_reference")
    failure = load_course(folder, "failure_cases")
    rows = []

    def keep(name, value, limit, condition):
        rows.append(dict(check=name, observed=value, criterion=limit, passed=bool(condition)))

    for method, solver, ref, dt in [
        ("FTCS", ours.solve_ftcs, reference.ftcs, 0.4 / 128**2),
        ("BE", ours.solve_backward_euler, reference.backward_euler, 0.0001),
        ("CN", ours.solve_crank_nicolson, reference.crank_nicolson, 0.001),
    ]:
        x, u, t = solver(127, dt, 0.1)
        xr, v, tr = ref(127, dt, 0.1)
        e = float(np.max(np.abs(u - v)))
        keep(method + " vs course full grid", e, "Linf < 1e-10", np.array_equal(x, xr) and abs(t - tr) < 1e-13 and e < 1e-10)
    demo = failure.wrong_boundary_demo()
    right = demo["correct (0, 0)"]
    wrong = demo["wrong (+0.1, -0.1)"]
    keep("wrong BC evades center-only check", wrong["centre_error"], "< 5e-4", wrong["centre_error"] < 5e-4)
    keep("wrong BC caught by full-grid check", wrong["linf"], "> 1e-3", wrong["linf"] > 1e-3)
    keep("correct BC passes full-grid check", right["linf"], "< 1e-3", right["linf"] < 1e-3)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if not all(r["passed"] for r in rows):
        raise AssertionError("Course cross-check failed.")
    print(f"{len(rows)} course comparisons passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("course_folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("course_crosscheck.csv"))
    args = parser.parse_args()
    crosscheck(args.course_folder, args.out)
