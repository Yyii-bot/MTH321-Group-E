"""Independent acceptance checks on persisted CSV results (zero solver imports)."""
import csv
import math
from pathlib import Path


def read(data: Path, name: str, **filters) -> list[dict]:
    with (data / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in filters.items())]


def check_results(output: Path) -> None:
    data = output / "data"
    checks = []

    def check(name, value, lower, upper, file):
        checks.append(
            dict(
                check=name,
                value=value,
                lower=lower,
                upper=upper,
                passed=math.isfinite(value) and lower <= value <= upper,
                source=file + ".csv",
            )
        )

    h2 = read(data, "heat_h2", case_id="H2b")
    check(
        "H2b temporal contamination, all grids/norms",
        max(float(r["time_space_ratio"]) for r in h2),
        0.0,
        0.05,
        "heat_h2",
    )
    for method in ("FTCS", "BE", "CN"):
        for norm in ("L2h", "Linf"):
            for case, level, key in [("H2a", 1024, "M"), ("H2b", 64, "N")]:
                (row,) = read(data, "heat_h2", case_id=case, scheme=method, norm=norm, **{key: level})
                target = 2.0 if method == "CN" or case == "H2b" else 1.0
                width = 0.15 if case == "H2b" else 0.1
                check(f"{case} {method} {norm} final order", float(row["order"]), target - width, target + width, "heat_h2")
        (h1,) = read(data, "heat_h1", scheme=method, step=256)
        check(f"H1 {method} full-grid Linf", float(h1["linf"]), 0.0, 0.001, "heat_h1")
        (row,) = read(data, "heat_h4", scheme=method)
        check(f"H4 {method} relative error", float(row["max_relative_error"]), 0.0, 5e-4, "heat_h4")
        for term in ("max_space_error", "max_time_error"):
            check(f"H4 {method} {term}", float(row[term]), 0.0, 2.5e-4, "heat_h4")
        check(f"H4 {method} sample count", len(read(data, "heat_h4_samples", scheme=method)), 7, 7, "heat_h4_samples")

    all_h3a = read(data, "heat_h3a")
    series = [r for r in all_h3a if r["step"] == "1"]
    for method in ("FTCS", "BE", "CN"):
        g = [r for r in series if r["scheme"] == method]
        check(
            f"H3a {method} measured/theoretical gain difference",
            max(abs(float(r["amplitude"]) - float(r["theoretical_g"])) for r in g),
            0.0,
            1e-10,
            "heat_h3a",
        )
    for r0, method, mode, lo, hi in [
        (0.51, "FTCS", 1, 0.99, 1.0),
        (0.51, "FTCS", 63, -1.1, -1.001),
        (0.49, "FTCS", 63, -1.0, -0.9),
        (5.0, "CN", 63, -1.0, -0.8),
        (5.0, "BE", 63, 0.0, 0.05),
    ]:
        (row,) = [r for r in series if r["scheme"] == method and int(r["mode"]) == mode and float(r["r"]) == r0]
        check(f"H3a {method} r={r0} m={mode} signed gain", float(row["amplitude"]), lo, hi, "heat_h3a")

    # Verify roundoff-noise ratio cutoff activates on heavily damped BE r=5, m=63
    be_high = [r for r in all_h3a if r["scheme"] == "BE" and int(r["mode"]) == 63 and float(r["r"]) == 5.0]
    disabled_count = sum(r["ratio_status"] == "roundoff_disabled" for r in be_high)
    check("H3a BE r=5 m=63 roundoff-disabled ratio steps", disabled_count, 1, 20, "heat_h3a")

    for method in ("BE", "CN"):
        traces = [r for r in all_h3a if r["scheme"] == method]
        increments = []
        for key in {(r["r"], r["mode"]) for r in traces}:
            values = [float(r["l2"]) for r in traces if (r["r"], r["mode"]) == key]
            increments.extend(b - a for a, b in zip(values, values[1:]))
        check(f"H3a {method} maximum positive L2 growth", max(0.0, max(increments)), 0.0, 1e-12, "heat_h3a")

    (row,) = [r for r in read(data, "heat_h3b", scheme="FTCS") if float(r["r"]) > 0.5]
    check("H3b FTCS pulse center beyond positivity threshold", float(row["center"]), -0.00122, -0.00119, "heat_h3b")
    for r0, lo, hi in [(0.75, 0.0, 0.0), (10.0, -1.0, -0.001)]:
        (row,) = [r for r in read(data, "heat_h3b", scheme="CN") if float(r["r"]) == r0]
        check(f"H3b CN r={r0} minimum", float(row["min_u"]), lo, hi, "heat_h3b")

    check("B1 hand, constant and consistency cases", sum(r["passed"] != "True" for r in read(data, "b1_checks")), 0, 0, "b1_checks")
    rk4_refs = read(data, "b2_rk4_reference")
    check("B2 RK4 reference rows tagged is_ref=True", sum(r["is_ref"] != "True" for r in rk4_refs), 0, 0, "b2_rk4_reference")
    for flux in ("Godunov", "GLF"):
        for file, key in [("b2_temporal", "p_time"), ("b2_spatial", "p_space")]:
            table = read(data, file, flux=flux)
            check(f"B2 {flux} {key} finest", float(table[-1][key]), 0.85, 1.15, file)
            check(
                f"B2 {flux} {key} RK4 reference difference fraction",
                max(float(r["ref_difference"]) / float(r["min_observed_time_error"]) for r in table),
                0.0,
                0.01,
                file,
            )
        check(
            f"B2 {flux} temporal contamination",
            max(float(r["time_space_ratio"]) for r in read(data, "b2_spatial", flux=flux)),
            0.0,
            0.05,
            "b2_spatial",
        )
        check(
            f"B3 {flux} shock position error / h",
            max(float(r["position_error"]) / float(r["h"]) for r in read(data, "b3_shocks", flux=flux)),
            0.0,
            2.0,
            "b3_shocks",
        )
        for n in (256, 512):
            (fit,) = read(data, "b3_fits", N=n, flux=flux)
            check(f"B3 {flux} fitted speed N={n}", float(fit["speed"]), 0.48, 0.52, "b3_fits")
        for file in ("b3_convergence", "b4_convergence"):
            table = read(data, file, flux=flux)
            check(f"{file} {flux} fine/coarse L1", float(table[-1]["max_l1"]) / float(table[0]["max_l1"]), 0.0, 0.999999, file)
        candidates = read(data, "b5_candidates", flux=flux)
        for selected in read(data, "b5_selected", flux=flux):
            target = float(selected["target"])
            first = min(int(r["N"]) for r in candidates if float(r["max_l1"]) <= target)
            check(f"B5 {flux} first grid for target {target}", int(selected["N"]), first, first, "b5_selected")
            check(f"B5 {flux} sample count target {target}", len(read(data, "b5_raw", flux=flux, N=first)), 7, 7, "b5_raw")

    (negative,) = read(data, "b3_fits", flux="nonconservative")
    check("B3 frozen negative control speed", abs(float(negative["speed"])), 0.0, 1e-12, "b3_fits")
    audits = read(data, "b4_audit_summary")
    check("B4 all invariant audits: failed runs", sum(r["passed"] != "True" for r in audits), 0, 0, "b4_audit_summary")
    check(
        "B4 maximum positive entropy residual",
        max(float(r["max_entropy_positive"]) for r in audits if r["case"] == "R"),
        0.0,
        1e-11,
        "b4_audit_summary",
    )

    with (output / "acceptance.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=checks[0].keys())
        writer.writeheader()
        writer.writerows(checks)
    if not all(r["passed"] for r in checks):
        raise ArithmeticError("Numerical acceptance failed; see acceptance.csv")
