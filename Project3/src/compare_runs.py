"""Compare deterministic tables from two completed full runs; timings are machine dependent."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


TIMING_ONLY = {"b5_batches", "b5_comparison", "b5_raw", "heat_h4_batches", "heat_h4_samples"}
TIMING_FIELDS = {
    "median_s",
    "q25_s",
    "q75_s",
    "iqr_s",
    "median_seconds",
    "q25_seconds",
    "q75_seconds",
    "iqr_seconds",
}


def same(a, b) -> bool:
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=2e-13) or (math.isnan(x) and math.isnan(y))


def verify_complete(folder: Path) -> str:
    """Check provenance, checksums, and table coverage before comparing values."""
    folder = Path(folder).resolve()
    metadata = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    if metadata.get("status") != "complete" or metadata.get("task") != "all":
        raise ValueError(f"Expected a completed full run: {folder}")
    version = metadata.get("source_sha256", "")
    if len(version) != 64:
        raise ValueError("Missing code/configuration fingerprint")
    named = set()
    with (folder / "manifest.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            name = row["path"]
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or name in named or row["source_sha256"] != version:
                raise ValueError(f"Inconsistent manifest entry: {name}")
            named.add(name)
            if not path.is_file() or path.stat().st_size != int(row["bytes"]):
                raise ValueError(f"Missing or truncated: {name}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["file_sha256"]:
                raise ValueError(f"Checksum mismatch: {name}")
    required = {
        "acceptance.csv",
        "raw_audit.csv",
        "supplement_acceptance.csv",
        "tests.txt",
        "data/heat_h1.csv",
        "data/heat_h4.csv",
        "data/b1_checks.csv",
        "data/b5_selected.csv",
        "data/heat_threshold.csv",
        "data/riemann_suite.csv",
        "data/linear_trajectories.csv",
    }
    if not required <= named:
        raise ValueError("Incomplete manifest: " + ", ".join(sorted(required - named)))
    if {file.relative_to(folder).as_posix() for file in (folder / "data").glob("*.csv")} != {
        s for s in named if s.startswith("data/") and s.endswith(".csv")
    }:
        raise ValueError("Untracked or missing numerical table.")
    return version


def compare(first: Path, second: Path) -> str:
    if verify_complete(first) != verify_complete(second):
        raise ValueError("Different source/configuration fingerprints.")
    files = sorted(p.name for p in (first / "data").glob("*.csv") if p.stem not in TIMING_ONLY)
    other = sorted(p.name for p in (second / "data").glob("*.csv") if p.stem not in TIMING_ONLY)
    if not files or files != other:
        raise ValueError("The two runs have different table sets or no numerical data.")
    cells = 0
    for name in files:
        with (first / "data" / name).open(encoding="utf-8-sig", newline="") as fa, (second / "data" / name).open(
            encoding="utf-8-sig", newline=""
        ) as fb:
            a, b = csv.DictReader(fa), csv.DictReader(fb)
            if a.fieldnames != b.fieldnames:
                raise ValueError(f"{name}: column mismatch")
            for i, (left, right) in enumerate(zip(a, b, strict=True), 2):
                for k in a.fieldnames:
                    if k not in TIMING_FIELDS:
                        if not same(left[k], right[k]):
                            raise ValueError(f"{name}, row {i}, column {k}: {left[k]} vs {right[k]}")
                        cells += 1
    return f"PASS: {len(files)} tables, {cells} matching non-timing fields."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(compare(args.first, args.second))
