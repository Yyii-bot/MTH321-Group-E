"""Reusable O(n) self-written Thomas (LDL^T) factorization for SPD tridiagonal systems.

Self-written vs. library boundary note:
- This module implements the symmetric positive-definite Thomas (LDL^T) algorithm
  directly in Python/NumPy float64 without calling external linear algebra solvers.
- Used when `backend="thomas"` is selected in `src/heat.py` and in `linear_study.py`
  to cross-check SciPy LAPACK (`dpttrf`/`dpttrs`).
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SymmetricTridiagonal:
    """A = L D L^T; stores pivots D and the first subdiagonal of unit lower L."""
    pivots: np.ndarray
    multipliers: np.ndarray

    @classmethod
    def factor(cls, diagonal, subdiagonal):
        pivots = np.array(diagonal, dtype=np.float64, copy=True)
        lower = np.asarray(subdiagonal, dtype=np.float64)
        if pivots.ndim != 1 or not pivots.size or lower.shape != (pivots.size - 1,):
            raise ValueError("A tridiagonal matrix needs n diagonal and n-1 off-diagonal entries.")
        if not np.isfinite(pivots).all() or not np.isfinite(lower).all():
            raise ValueError("Matrix coefficients must be finite.")
        multipliers = np.empty_like(lower)
        for i, edge in enumerate(lower):
            if pivots[i] <= 0 or not np.isfinite(pivots[i]):
                raise np.linalg.LinAlgError(f"Nonpositive or nonfinite pivot at row {i}.")
            multipliers[i] = edge / pivots[i]
            pivots[i + 1] -= multipliers[i] * edge
        if pivots[-1] <= 0 or not np.isfinite(pivots[-1]):
            raise np.linalg.LinAlgError("The final pivot is nonpositive or nonfinite.")
        pivots.setflags(write=False)
        multipliers.setflags(write=False)
        return cls(pivots, multipliers)

    def solve(self, rhs):
        """Solve one RHS or a matrix of RHS columns by reusing stored factors."""
        answer = np.array(rhs, dtype=np.float64, copy=True)
        if answer.ndim not in (1, 2) or answer.shape[0] != self.pivots.size:
            raise ValueError("RHS first dimension must equal the matrix order.")
        if not np.isfinite(answer).all():
            raise ValueError("RHS must contain finite values.")
        for i, multiplier in enumerate(self.multipliers):
            answer[i + 1] -= multiplier * answer[i]
        answer /= self.pivots if answer.ndim == 1 else self.pivots[:, None]
        for i in range(len(self.multipliers) - 1, -1, -1):
            answer[i] -= self.multipliers[i] * answer[i + 1]
        return answer
