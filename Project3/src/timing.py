"""Unified fair timing & environment provenance framework shared by H4 and B5.

Protocol (Project 3 Checklist Part 01):
- Same machine, float64 dtype, single-thread BLAS/OMP env vars, same code revision.
- Warm up every candidate, then run >= 7 rotating interleaved rounds.
- Calibrate fixed positive batch counts per candidate so every measured batch
  accumulates >= 0.1 s wall time, then divide by batch size.
- Exclude reference solutions, plotting, audit, and file I/O from timed callables.
- Record environment metadata, raw per-round timings, median, Q25, Q75, and IQR.
"""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np


THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def enforce_single_thread() -> dict[str, str]:
    """Force single-threaded BLAS/OpenMP environment variables and return their values."""
    for name in THREAD_VARS:
        os.environ[name] = "1"
    return {name: os.environ.get(name, "") for name in THREAD_VARS}


def source_hash(root: Path) -> str:
    """Compute SHA-256 fingerprint across all source, CLI, config, and dependency files."""
    digest = hashlib.sha256()
    files = sorted(
        [
            *(root / "src").glob("*.py"),
            *(root / "project3").glob("*.py"),
            *(root / "configs").glob("*.json"),
            root / "run.py",
            root / "requirements.txt",
            root / "pyproject.toml",
        ]
    )
    for file in files:
        if file.is_file():
            digest.update(file.relative_to(root).as_posix().encode("utf-8"))
            digest.update(file.read_bytes())
    return digest.hexdigest()


def collect_environment(root: Path, task: str) -> dict:
    """Collect reproducible hardware, software, thread, and code-fingerprint metadata."""
    thread_env = {name: os.environ.get(name, "unset") for name in THREAD_VARS}
    return dict(
        task=task,
        started_utc=datetime.now(timezone.utc).isoformat(),
        status="running",
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        dtype="float64",
        threads=1,
        thread_env=thread_env,
        source_sha256=source_hash(root),
        packages={
            pkg: importlib.metadata.version(pkg)
            for pkg in ("numpy", "scipy", "matplotlib", "pytest")
        },
    )


def _elapsed(solve, count: int) -> float:
    start = perf_counter()
    for _ in range(count):
        solve()
    return perf_counter() - start


def summarize_timings(samples: list[float]) -> dict[str, float]:
    """Return median, q25, q75, and IQR for timing replicates."""
    q25, med, q75 = np.percentile(samples, [25, 50, 75])
    return dict(
        median=float(med),
        q25=float(q25),
        q75=float(q75),
        iqr=float(q75 - q25),
    )


def benchmark(functions: dict, batch_log: list | None = None, *, repeats: int = 7, min_batch_seconds: float = 0.1) -> dict[str, list[float]]:
    """Warm up, calibrate fixed batch sizes >= 0.1 s, and run rotating interleaved rounds."""
    names = list(functions)
    if not names:
        raise ValueError("At least one solver callable is required for benchmarking.")
    if repeats < 7:
        raise ValueError("Fair timing protocol requires at least 7 interleaved rounds.")
    if min_batch_seconds < 0.1:
        raise ValueError("Minimum batch duration must be at least 0.1 s.")

    batches = {}
    for name, solve in functions.items():
        solve()  # warm-up
        count = 1
        while True:
            elapsed = _elapsed(solve, count)
            if elapsed >= max(0.14, 1.4 * min_batch_seconds):
                break
            scale = min(32, max(2, int((1.6 * min_batch_seconds) / max(elapsed, 1e-9)) + 1))
            count *= scale
        batches[name] = count

    while True:
        samples = {name: [] for name in names}
        raw = []
        too_short = set()
        for repeat in range(repeats):
            offset = repeat % len(names)
            for position, name in enumerate(names[offset:] + names[:offset], 1):
                count = batches[name]
                seconds = _elapsed(functions[name], count)
                if seconds < min_batch_seconds:
                    too_short.add(name)
                per_solve = seconds / count
                samples[name].append(per_solve)
                raw.append(
                    dict(
                        candidate=name,
                        repeat=repeat + 1,
                        position=position,
                        batch_size=count,
                        elapsed_seconds=seconds,
                        seconds=per_solve,
                    )
                )
        if not too_short:
            if batch_log is not None:
                batch_log.extend(raw)
            return samples
        for name in too_short:
            batches[name] *= 2
