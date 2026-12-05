"""Locked experiment configuration loader for configs/heat.json and configs/burgers.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"


def load_configs() -> dict:
    """Load locked H1-H4 and B1-B5 experiment configurations."""
    heat_cfg = json.loads((CONFIG_DIR / "heat.json").read_text(encoding="utf-8"))
    burgers_cfg = json.loads((CONFIG_DIR / "burgers.json").read_text(encoding="utf-8"))
    return {"heat": heat_cfg, "burgers": burgers_cfg}


CONFIG = load_configs()
