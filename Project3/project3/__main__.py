"""Unified CLI entrypoint: `python -m project3 all [--out DIR]` (supports sub-modules)."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Enforce single-threaded BLAS/OpenMP BEFORE importing numpy/scipy
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"
os.environ["MPLBACKEND"] = "Agg"

from timing import collect_environment, enforce_single_thread


def _run_pytest_gate(output: Path) -> None:
    """Mandatory unit-test gate: all tests in tests/ must pass before running experiments."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) if not existing else f"{SRC}{os.pathsep}{existing}"
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    log = result.stdout + result.stderr
    (output / "tests.txt").write_text(log, encoding="utf-8")
    print(log, flush=True)
    result.check_returncode()


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m project3",
        description="Project 3 unified CLI: 1D Heat (H1-H4) & Inviscid Burgers (B1-B5) + Extensions.",
    )
    parser.add_argument(
        "task",
        choices=["all", "heat", "burgers", "extensions", "test", "compare"],
        default="all",
        nargs="?",
        help="Sub-module to execute (default: all).",
    )
    parser.add_argument("--out", type=Path, help="New or empty output directory.")
    parser.add_argument("compare_dirs", nargs="*", help="Two completed run directories (for `compare` task).")
    args = parser.parse_args(argv)

    if args.task == "compare":
        if len(args.compare_dirs) != 2:
            parser.error("`python -m project3 compare DIR1 DIR2` requires two run directories.")
        from compare_runs import compare

        print(compare(Path(args.compare_dirs[0]), Path(args.compare_dirs[1])))
        return

    enforce_single_thread()
    now = datetime.now(timezone.utc)
    output = (args.out or ROOT / "runs" / now.strftime("%Y%m%dT%H%M%S%fZ")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error(f"Choose a new or empty directory: {output}")

    metadata = collect_environment(ROOT, args.task)

    def record():
        (output / "environment.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    record()
    try:
        print("Running mandatory pytest unit-test gate (tests/) ...", flush=True)
        _run_pytest_gate(output)
        if args.task != "test":
            data = output / "data"
            data.mkdir()
            if args.task in {"heat", "all"}:
                import heat_experiments

                print("Running Heat H1-H4 ...", flush=True)
                heat_experiments.run(data)
            if args.task in {"burgers", "all"}:
                import burgers_experiments

                print("Running Burgers B1-B5 ...", flush=True)
                burgers_experiments.run(data)
            from figures import make_figures

            make_figures(data, output / "figures")
            if args.task in {"all", "extensions"}:
                import extensions

                print("Running Thomas cross-checks, H5 threshold and B6 Riemann suite ...", flush=True)
                extensions.run(data)
                extensions.check(output)
                extensions.make_figure(data, output / "figures")
            if args.task == "all":
                from verification import check_results

                check_results(output)
                from evidence_audit import audit

                audit(output)
                from summary import write_summary

                write_summary(output)
            with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["path", "bytes", "file_sha256", "source_sha256"])
                for artifact in sorted(output.rglob("*")):
                    if artifact.is_file() and artifact.name not in {"manifest.csv", "environment.json"}:
                        writer.writerow(
                            [
                                artifact.relative_to(output).as_posix(),
                                artifact.stat().st_size,
                                hashlib.sha256(artifact.read_bytes()).hexdigest(),
                                metadata["source_sha256"],
                            ]
                        )
        metadata["status"] = "complete"
    except BaseException as error:
        metadata.update(status="failed", error=str(error))
        raise
    finally:
        metadata["finished_utc"] = datetime.now(timezone.utc).isoformat()
        record()
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
