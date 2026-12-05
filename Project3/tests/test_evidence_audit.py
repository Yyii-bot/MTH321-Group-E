import csv

import pytest

from evidence_audit import _h4_timing_group, _mass_group, _timing_group, audit


def shock_mass_fixture():
    dt = 0.1
    rows = []
    for i in range(5):
        t = i * dt
        rows.append(
            dict(
                step=i,
                t=t,
                dt=dt,
                mass=1 + 0.5 * t,
                F_L=0.5,
                F_R=0.0,
                mass_residual=0.0,
                boundary_integral=-0.5 * t,
                boundary_absolute_integral=0.5 * t,
                mass_scale=1.0,
            )
        )
    summary = dict(max_mass_residual=0.0, max_scaled_mass_residual=0.0, max_exact_mass_error=0.0)
    return rows, summary


def test_reconstruct_before_trusting_summary():
    rows, summary = shock_mass_fixture()
    assert all(r["passed"] for r in _mass_group("J", "GLF", 8, 4, rows, summary))
    rows[2]["F_L"] = 0.25
    assert not all(r["passed"] for r in _mass_group("J", "GLF", 8, 4, rows, summary))


def test_missing_step_is_visible():
    rows, summary = shock_mass_fixture()
    with pytest.raises(ValueError, match="missing"):
        _mass_group("J", "Godunov", 8, 4, rows[:2] + rows[3:], summary)


def test_rebuild_quartiles_from_original_batches_b5_and_h4():
    seconds = [0.01 * i for i in range(1, 8)]
    raw_b5 = [dict(trial=i + 1, seconds=v) for i, v in enumerate(seconds)]
    batches = [dict(repeat=i + 1, seconds=v, batch_size=20, elapsed_seconds=20 * v) for i, v in enumerate(seconds)]
    cand = dict(flux="Godunov", N=32, median_seconds=0.04, iqr_seconds=0.03, q25_seconds=0.025, q75_seconds=0.055)
    assert _timing_group(cand, raw_b5, batches)["passed"]
    cand["median_seconds"] = 0.001
    assert not _timing_group(cand, raw_b5, batches)["passed"]

    raw_h4 = [dict(repeat=i + 1, seconds=v) for i, v in enumerate(seconds)]
    h4_row = dict(scheme="CN", median_s=0.04, iqr_s=0.03, q25_s=0.025, q75_s=0.055)
    assert _h4_timing_group(h4_row, raw_h4, batches)["passed"]
    h4_row["median_s"] = 0.001
    assert not _h4_timing_group(h4_row, raw_h4, batches)["passed"]


def test_completely_absent_experiments_fail(tmp_path):
    with pytest.raises(ValueError, match="audit failed"):
        audit(tmp_path)
    with (tmp_path / "raw_audit.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and all(r["passed"] == "False" for r in rows)
