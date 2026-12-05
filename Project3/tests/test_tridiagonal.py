import numpy as np
import pytest

from tridiagonal import SymmetricTridiagonal


@pytest.mark.parametrize("n", [1, 2, 17, 63])
def test_nonconstant_coefficients_multiple_rhs(n):
    rng = np.random.default_rng(1703 + n)
    off = rng.uniform(-0.8, 0.8, n - 1)
    diag = 1 + np.r_[0.0, abs(off)] + np.r_[abs(off), 0.0]
    matrix = np.diag(diag) + np.diag(off, -1) + np.diag(off, 1)
    rhs = rng.normal(size=(n, 3))
    preserved = rhs.copy()
    factor = SymmetricTridiagonal.factor(diag, off)
    reference = np.linalg.solve(matrix, rhs)
    np.testing.assert_allclose(factor.solve(rhs), reference, atol=2e-14, rtol=2e-14)
    np.testing.assert_allclose(factor.solve(rhs[:, 1]), reference[:, 1], atol=2e-14, rtol=2e-14)
    np.testing.assert_array_equal(rhs, preserved)
    assert not factor.pivots.flags.writeable


@pytest.mark.parametrize(
    "diag,off,error",
    [
        ([1.0, 1.0], [2.0], np.linalg.LinAlgError),
        ([0.0, 3.0], [1.0], np.linalg.LinAlgError),
        ([1.0, np.nan], [0.0], ValueError),
        ([1.0], [1.0], ValueError),
    ],
)
def test_invalid_matrix(diag, off, error):
    with pytest.raises(error):
        SymmetricTridiagonal.factor(diag, off)
