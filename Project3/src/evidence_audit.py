"""Reconstruct H4, B3, B4, and B5 diagnostics independently from saved CSV evidence."""
from collections import defaultdict
import csv
import math
from pathlib import Path
from statistics import median, quantiles


SCHEMES = ("FTCS", "BE", "CN")
FLUXES = ("Godunov", "GLF")
GRIDS = (64, 128, 256, 512)
TARGETS = (0.012, 0.006, 0.003)


def _read(data: Path, table: str) -> list[dict]:
    with (data / (table + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(row: dict, key: str) -> float:
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"nonfinite {key} in {row.get('case_id', 'table')}")
    return value


def _groups(rows: list[dict], keys: list[str]) -> dict:
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    return dict(grouped)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _one(rows: list[dict]) -> dict:
    _require(len(rows) == 1, "a unique summary row is required")
    return rows[0]


def _result(check, group, observed, criterion, passed, source):
    return dict(check=check, group=group, observed=observed, criterion=criterion, passed=bool(passed), source=source)


def _crossing(xs, values, level):
    hits = [x for x, u in zip(xs, values) if u == level]
    for j in range(1, len(xs)):
        a, b = values[j - 1], values[j]
        if (a - level) * (b - level) < 0:
            hits.append(xs[j - 1] + (xs[j] - xs[j - 1]) * (level - a) / (b - a))
    _require(len(hits) == 1, f"expected one crossing of {level}, found {len(hits)}")
    return hits[0]


def _h4_timing_group(summary_row, samples, batches):
    scheme = summary_row["scheme"]
    expected = list(range(1, 8))
    samples = sorted(samples, key=lambda r: int(r["repeat"]))
    batches = sorted(batches, key=lambda r: int(r["repeat"]))
    _require([int(r["repeat"]) for r in samples] == [int(r["repeat"]) for r in batches] == expected,
             "all seven paired H4 timing replicates are required")
    vals = [_number(r, "seconds") for r in samples]
    counts = {int(r["batch_size"]) for r in batches}
    _require(len(counts) == 1 and min(counts) > 0, "H4 batch size must be positive and fixed")
    elapsed = [_number(r, "elapsed_seconds") for r in batches]
    _require(min(elapsed) >= 0.1, "an accepted H4 batch was shorter than 0.1 s")
    q1, _, q3 = quantiles(vals, n=4, method="inclusive")
    observed = max(abs(v - e / int(b["batch_size"])) for v, e, b in zip(vals, elapsed, batches))
    observed = max(
        observed,
        max(abs(_number(b, "seconds") - v) for b, v in zip(batches, vals)),
        abs(q1 - _number(summary_row, "q25_s")),
        abs(q3 - _number(summary_row, "q75_s")),
        abs((q3 - q1) - _number(summary_row, "iqr_s")),
        abs(median(vals) - _number(summary_row, "median_s")),
    )
    return _result(
        "H4 reconstructed batch, median and IQR",
        scheme,
        observed,
        "max discrepancy <= 1e-12 s",
        observed <= 1e-12,
        "heat_h4_batches.csv heat_h4_samples.csv heat_h4.csv",
    )


def _check_h4_cost(data: Path):
    summary = _groups(_read(data, "heat_h4"), ["scheme"])
    samples = _groups(_read(data, "heat_h4_samples"), ["scheme"])
    batches = _groups(_read(data, "heat_h4_batches"), ["candidate"])
    expected = {(s,) for s in SCHEMES}
    _require(set(summary) == set(samples) == set(batches) == expected, "missing H4 timing scheme")
    return [_h4_timing_group(_one(summary[(s,)]), samples[(s,)], batches[(s,)]) for s in SCHEMES]


def _shock_group(flux, n, shocks, fit, profile):
    rows = sorted(shocks, key=lambda r: int(r["step"]))
    m = int(fit["M"])
    _require(m % 4 == 0 and [int(r["step"]) for r in rows] == [i * m // 4 for i in (1, 2, 3, 4)],
             "four quarter-time shock locations required")
    times = [_number(r, "t") for r in rows]
    positions = [_number(r, "x_shock") for r in rows]
    _require(all(abs(t - e) < 1e-12 for t, e in zip(times, (0.1, 0.2, 0.3, 0.4))), "incorrect shock observation times")
    field = sorted(profile, key=lambda r: int(r["cell"]))
    _require([int(r["cell"]) for r in field] == list(range(n)), "incomplete or duplicated terminal cells")
    h = 2.0 / n
    xs = [_number(r, "x") for r in field]
    values = [_number(r, "numerical") for r in field]
    _require(all(abs(x - (-1.0 + (j + 0.5) * h)) < 1e-12 for j, x in enumerate(xs)), "incorrect shock grid centers")
    _require(all(abs(_number(r, "t") - 0.4) < 1e-12 for r in field), "profile is not at terminal time")
    pos = _crossing(xs, values, 0.5)
    width = _crossing(xs, values, 0.1) - _crossing(xs, values, 0.9)
    l1 = h * math.fsum(abs(u - max(0.0, min(1.0, (0.2 - (-1.0 + j * h)) / h))) for j, u in enumerate(values))
    time_mean = math.fsum(times) / 4.0
    pos_mean = math.fsum(positions) / 4.0
    speed = math.fsum((t - time_mean) * (p - pos_mean) for t, p in zip(times, positions)) / math.fsum(
        (t - time_mean) ** 2 for t in times
    )
    diff = max(
        abs(pos - positions[-1]),
        abs(width - _number(rows[-1], "width")),
        abs(l1 - _number(rows[-1], "err_l1")),
        abs(speed - _number(fit, "speed")),
        abs(pos_mean - speed * time_mean - _number(fit, "intercept")),
    )
    group = f"{flux} N={n}"
    evidence = "b3_profiles.csv b3_shocks.csv b3_fits.csv"
    results = [_result("B3 terminal profile and four-point fit", group, diff, "max discrepancy <= 1e-11", diff <= 1e-11, evidence)]
    if flux == "nonconservative":
        results.append(_result("B3 frozen control", group, speed, "absolute speed <= 1e-12", abs(speed) <= 1e-12, evidence))
    elif n >= 256:
        results.append(_result("B3 shock speed", group, speed, "0.48 <= speed <= 0.52", 0.48 <= speed <= 0.52, evidence))
    return results


def _check_shocks(data: Path):
    keys = ["flux", "N"]
    shocks = _groups(_read(data, "b3_shocks"), keys)
    profiles = _groups(_read(data, "b3_profiles"), keys)
    fits = _groups(_read(data, "b3_fits"), keys)
    expected = {(f, str(n)) for f in FLUXES for n in GRIDS} | {("nonconservative", "256")}
    _require(set(shocks) == set(profiles) == set(fits) == expected, "missing or unexpected B3 configurations")
    rows = []
    for f, n in sorted(expected):
        rows.extend(_shock_group(f, int(n), shocks[f, n], _one(fits[f, n]), profiles[f, n]))
    return rows


def _mass_group(case, flux, n, m, history, summary):
    data = sorted(history, key=lambda r: int(r["step"]))
    _require([int(r["step"]) for r in data] == list(range(m + 1)), "missing/duplicated time step")
    final = 0.25 if case == "S" else 0.4
    dt = final / m
    base = 0.0 if case == "R" else 1.0
    initial_l1 = base if case == "S" else (2.0 if case == "R" else 1.0)
    signed = absolute = reported_diff = peak = scaled_peak = physical = 0.0
    for i, r in enumerate(data):
        t = _number(r, "t")
        _require(abs(t - i * dt) < 1e-12 and abs(_number(r, "dt") - dt) < 1e-13, "misaligned time step")
        if i:
            left, right = _number(r, "F_L"), _number(r, "F_R")
            signed += dt * (right - left)
            absolute += dt * (abs(right) + abs(left))
            if case == "S":
                reported_diff = max(reported_diff, abs(left - right))
            else:
                reported_diff = max(reported_diff, abs(left - 0.5), abs(right - (0.0 if case == "J" else 0.5)))
        scale = max(1.0, initial_l1, absolute)
        mass = _number(r, "mass")
        residual = mass - base + signed
        peak = max(peak, abs(residual))
        scaled_peak = max(scaled_peak, abs(residual) / scale)
        physical = max(physical, abs(mass - (base + 0.5 * t if case == "J" else base)))
        reported_diff = max(
            reported_diff,
            abs(signed - _number(r, "boundary_integral")),
            abs(absolute - _number(r, "boundary_absolute_integral")),
            abs(residual - _number(r, "mass_residual")),
            abs(scale - _number(r, "mass_scale")),
        )
    reported_diff = max(
        reported_diff,
        abs(peak - _number(summary, "max_mass_residual")),
        abs(scaled_peak - _number(summary, "max_scaled_mass_residual")),
        abs(physical - _number(summary, "max_exact_mass_error")),
    )
    key = f"{case} {flux} N={n} M={m}"
    source = "b4_audit_steps.csv b4_audit_summary.csv"
    return [
        _result("B4 boundary flux and reported mass budget", key, reported_diff, "max discrepancy <= 1e-11", reported_diff <= 1e-11, source),
        _result("B4 reconstructed normalized mass residual", key, scaled_peak, "max residual/scale <= 1e-11", scaled_peak <= 1e-11, source),
        _result("B4 physical mass", key, physical, "max error <= 1e-11", physical <= 1e-11, source),
    ]


def _check_mass(data: Path):
    keys = ["case", "flux", "N", "M"]
    steps = _groups(_read(data, "b4_audit_steps"), keys)
    summaries = _groups(_read(data, "b4_audit_summary"), keys)
    _require(set(steps) == set(summaries), "mass audit and summary configuration sets differ")
    required = {(case, f, str(n), str(4 * math.ceil(0.4 * n / 4))) for case in ("J", "R") for f in FLUXES for n in GRIDS}
    required.update(("S", f, "64", str(m)) for f in FLUXES for m in (64, 128, 256, 512, 1024))
    required.update(("S", f, str(n), str(8 * n)) for f in FLUXES for n in GRIDS)
    _require(required <= set(steps), "mass audit is missing a required configuration")
    results = []
    for key, history in sorted(steps.items()):
        case, flux, n, m = key
        results.extend(_mass_group(case, flux, int(n), int(m), history, _one(summaries[key])))
    return results


def _timing_group(candidate, raw, batches):
    key = f'{candidate["flux"]} N={candidate["N"]}'
    expected = list(range(1, 8))
    raw = sorted(raw, key=lambda r: int(r["trial"]))
    batches = sorted(batches, key=lambda r: int(r["repeat"]))
    _require([int(r["trial"]) for r in raw] == [int(r["repeat"]) for r in batches] == expected,
             "all seven paired timing replicates are required")
    vals = [_number(r, "seconds") for r in raw]
    counts = {int(r["batch_size"]) for r in batches}
    _require(len(counts) == 1 and min(counts) > 0, "batch size must be positive and fixed")
    elapsed = [_number(r, "elapsed_seconds") for r in batches]
    _require(min(elapsed) >= 0.1, "an accepted batch was shorter than 0.1 s")
    q1, _, q3 = quantiles(vals, n=4, method="inclusive")
    observed = max(abs(v - e / int(b["batch_size"])) for v, e, b in zip(vals, elapsed, batches))
    observed = max(
        observed,
        max(abs(_number(b, "seconds") - v) for b, v in zip(batches, vals)),
        abs(q1 - _number(candidate, "q25_seconds")),
        abs(q3 - _number(candidate, "q75_seconds")),
        abs((q3 - q1) - _number(candidate, "iqr_seconds")),
        abs(median(vals) - _number(candidate, "median_seconds")),
    )
    return _result(
        "B5 reconstructed batch, median and IQR",
        key,
        observed,
        "max discrepancy <= 1e-12 s",
        observed <= 1e-12,
        "b5_batches.csv b5_raw.csv b5_candidates.csv",
    )


def _check_cost(data: Path):
    keys = ["flux", "N"]
    candidates = _groups(_read(data, "b5_candidates"), keys)
    raw = _groups(_read(data, "b5_raw"), keys)
    batches = _groups(_read(data, "b5_batches"), ["candidate"])
    expected = {(f, str(n)) for f in FLUXES for n in (*GRIDS, 1024)}
    _require(expected <= set(candidates) and set(candidates) == set(raw), "missing B5 candidate or raw timing grid")
    _require(set(batches) == {(f + "_" + n,) for f, n in candidates}, "batch and candidate identifiers differ")
    selections = _read(data, "b5_selected")
    chosen = {(r["flux"], _number(r, "target")): r for r in selections}
    _require(len(selections) == len(chosen) == 6 and set(chosen) == {(f, t) for f in FLUXES for t in TARGETS},
             "B5 must have both fluxes at all three target levels exactly once")
    results = []
    cand = {key: _one(rows) for key, rows in candidates.items()}
    for (flux, n), r in sorted(cand.items()):
        e = max(_number(r, f"q{i}_l1") for i in range(1, 5))
        _require(e >= 0 and abs(e - _number(r, "max_l1")) <= 1e-13, "B5 candidate max L1 inconsistent")
        results.append(_timing_group(r, raw[flux, n], batches[(flux + "_" + n,)]))
    for (flux, target), r in sorted(chosen.items()):
        accepted = [int(n) for (f, n), v in cand.items() if f == flux and _number(v, "max_l1") <= target]
        _require(accepted, "no eligible grid for target")
        first = min(accepted)
        expectedrow = cand[flux, str(first)]
        matches = int(r["N"]) == first and int(r["M"]) == int(expectedrow["M"])
        for field in ("max_l1", "q1_l1", "q2_l1", "q3_l1", "q4_l1", "median_seconds", "iqr_seconds"):
            matches = matches and abs(_number(r, field) - _number(expectedrow, field)) < 1e-12
        results.append(
            _result(
                "B5 first eligible grid and measurements",
                f"{flux} target={target}",
                r["N"],
                f"first eligible N = {first}, selected row agrees",
                matches,
                "b5_candidates.csv b5_selected.csv",
            )
        )
    return results


def audit(output_dir: Path):
    """Write raw_audit.csv covering H4, B3, B4, and B5 and raise on any discrepancy."""
    output_dir = Path(output_dir)
    verdicts = []
    for label, verify in (("H4", _check_h4_cost), ("B3", _check_shocks), ("B4", _check_mass), ("B5", _check_cost)):
        try:
            verdicts.extend(verify(output_dir / "data"))
        except (ArithmeticError, ValueError, KeyError, OSError, IndexError) as error:
            verdicts.append(
                _result(label + " complete inputs", "coverage", str(error), "all required cases, fields, rows and steps", False, "see emitted detail")
            )
    with (output_dir / "raw_audit.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=verdicts[0].keys())
        writer.writeheader()
        writer.writerows(verdicts)
    if not all(r["passed"] for r in verdicts):
        raise ValueError("Raw evidence audit failed: inspect raw_audit.csv")
    return verdicts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_folder", type=Path)
    args = parser.parse_args()
    print(f"Passed {len(audit(args.results_folder))} independent evidence checks.")
