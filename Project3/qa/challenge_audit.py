"""Deliberately corrupt temporary copies of authentic tables and verify audit rejection."""
import csv
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evidence_audit import audit


def main():
    cases = [
        ("H4: tampered median solve time", "heat_h4", "median_s"),
        ("B4: incorrect saved boundary flux", "b4_audit_steps", "F_L"),
        ("B3: wrong published shock speed", "b3_fits", "speed"),
        ("B5: missing accuracy target", "b5_selected", None),
    ]
    reports = []
    for label, stem, column in cases:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copytree(ROOT / "results" / "data", folder / "data")
            file = folder / "data" / (stem + ".csv")
            with file.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            if column is None:
                rows.pop()
            else:
                index = 1 if stem == "b4_audit_steps" else 0
                rows[index][column] = str(float(rows[index][column]) + 0.1)
            with file.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            try:
                audit(folder)
            except ValueError:
                with (folder / "raw_audit.csv").open(encoding="utf-8-sig") as f:
                    failures = [r for r in csv.DictReader(f) if r["passed"] == "False"]
                assert any(r["check"].startswith(label[:2]) for r in failures), label
                reports.append(
                    dict(
                        alteration=label,
                        source=file.name,
                        outcome="rejected",
                        failed_checks=len(failures),
                        first_failed_check=failures[0]["check"],
                    )
                )
            else:
                raise AssertionError(f"Corruption went undetected: {label}")
    dest = Path(__file__).with_name("challenge_results.csv")
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=reports[0].keys())
        writer.writeheader()
        writer.writerows(reports)
    print(f"Rejected all {len(reports)} intentionally damaged copies.")


if __name__ == "__main__":
    main()
