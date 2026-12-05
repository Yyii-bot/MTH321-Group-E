import json
from pathlib import Path

import numpy as np
import pytest

from burgers import step
from compare_runs import verify_complete
from diagnostics import observed_order


def test_speed_bound_covers_both_cells_and_ghosts():
    states = [4.0, 4.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="wave speeds"):
        step(states, "J", "GLF", 0.5, ghost=(4.0, 0.0))
    with pytest.raises(ValueError, match="wave speeds"):
        step([1.0, 1.0, 0.0, 0.0], "J", "GLF", 0.125, ghost=(4.0, 0.0))
    new, faces = step(states, "J", "GLF", 0.125, ghost=(4.0, 0.0), speed_bound=4.0)
    assert np.max(new) <= 4 and np.min(new) >= 0
    np.testing.assert_allclose(np.sum(new) - sum(states), 0.125 * (faces[0] - faces[-1]))


@pytest.mark.parametrize("bad", [[1.0, np.nan], [[1.0, 0.0]], []])
def test_step_rejects_invalid_states(bad):
    with pytest.raises(ValueError):
        step(bad, "S", "Godunov", 0.2)


@pytest.mark.parametrize("p", [0.5, 1.0, 2.0, 3.0])
def test_unequal_refinement_ratio(p):
    coarse, fine = 1 / 24, 1 / 40
    assert observed_order(coarse, fine, coarse**p, fine**p) == pytest.approx(p)


def test_failed_or_partial_run_is_not_reproducible(tmp_path: Path):
    (tmp_path / "environment.json").write_text(json.dumps({"task": "heat", "status": "complete"}))
    with pytest.raises(ValueError, match="full run"):
        verify_complete(tmp_path)
