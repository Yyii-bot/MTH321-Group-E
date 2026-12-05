"""Governance & architecture tests enforcing Project 3 ironclad rules."""
import ast
from pathlib import Path

import pytest

from config_loader import CONFIG, CONFIG_DIR, ROOT
from timing import THREAD_VARS, benchmark, enforce_single_thread


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def test_solvers_strictly_isolated_from_references():
    """Ironclad rule: core solvers src/heat.py and src/burgers.py must NEVER import references."""
    for solver_file in (ROOT / "src" / "heat.py", ROOT / "src" / "burgers.py"):
        imports = _imported_modules(solver_file)
        assert not any("reference" in mod for mod in imports), f"{solver_file.name} imported a reference module: {imports}"
        source = solver_file.read_text(encoding="utf-8")
        for forbidden in ("def exact_heat", "def exact_burgers", "def characteristic_feet"):
            assert forbidden not in source, f"{solver_file.name} defines analytical reference `{forbidden}`"


def test_standard_directory_layout_and_locked_configs():
    for folder in ("src", "configs", "tests", "project3"):
        assert (ROOT / folder).is_dir(), f"Missing required directory: {folder}/"
    for module in ("heat.py", "burgers.py", "references.py", "diagnostics.py", "timing.py"):
        assert (ROOT / "src" / module).is_file(), f"Missing required module: src/{module}"
    assert (CONFIG_DIR / "heat.json").is_file()
    assert (CONFIG_DIR / "burgers.json").is_file()
    for case_id in ("H1", "H2a", "H2b", "H3a", "H3b", "H4"):
        assert case_id in CONFIG["heat"]
    for case_id in ("B1", "B2", "B3", "B4", "B5"):
        assert case_id in CONFIG["burgers"]


def test_timing_protocol_guards():
    env = enforce_single_thread()
    assert all(env[v] == "1" for v in THREAD_VARS)
    with pytest.raises(ValueError):
        benchmark({"a": lambda: None}, repeats=3)
    with pytest.raises(ValueError):
        benchmark({"a": lambda: None}, min_batch_seconds=0.01)
