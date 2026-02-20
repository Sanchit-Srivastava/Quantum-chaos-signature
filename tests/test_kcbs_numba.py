"""Numerical parity tests between NumPy and Numba KCBS implementations."""

import numpy as np
import pytest

pytest.importorskip("numba")

from src.core.states.basis import dicke_state
from src.kcbs import optimize as kcbs_opt
from src.kcbs.optimize import _objective_with_grad
from src.kcbs.objective_numba import _objective_with_grad_numba


def _random_density_matrix(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    real = rng.normal(size=(3, 3))
    imag = rng.normal(size=(3, 3))
    A = real + 1j * imag
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    return rho


@pytest.mark.parametrize("seed", range(5))
def test_objective_agrees_with_numba(seed: int) -> None:
    """Gradient/value from Numba kernel must match NumPy reference."""
    rng = np.random.default_rng(seed)
    params = np.concatenate(
        [rng.uniform(0, np.pi, 5), rng.uniform(0, 2 * np.pi, 5)]
    )
    rho = _random_density_matrix(seed + 100)

    value_np, grad_np = _objective_with_grad(params, rho)
    value_nb, grad_nb = _objective_with_grad_numba(params, rho)

    assert pytest.approx(value_np, rel=1e-11, abs=1e-11) == value_nb
    assert np.allclose(grad_np, grad_nb, rtol=1e-11, atol=1e-11)


def test_kcbs_violation_result_matches_numpy(monkeypatch) -> None:
    """kcbs_violation_result should produce the same optimum with or without Numba."""
    rho = dicke_state(np.pi / 6, np.pi / 4, "0")

    np.random.seed(123)
    res_numba = kcbs_opt.kcbs_violation_result(rho, n_trials=4, profile=False)

    monkeypatch.setattr(kcbs_opt, "_HAS_NUMBA", False)
    monkeypatch.setattr(kcbs_opt, "_objective_with_grad_numba", None, raising=False)

    np.random.seed(123)
    res_numpy = kcbs_opt.kcbs_violation_result(rho, n_trials=4, profile=False)

    assert res_numba.value is not None
    assert res_numpy.value is not None
    # Allow slightly looser tolerance because multi-start optimizers can settle
    # in equivalent optima separated by ~1e-4 when using different objective
    # backends. This is acceptable since both are within physical tolerance.
    assert pytest.approx(res_numba.value, rel=1e-4, abs=1e-4) == res_numpy.value
    assert np.allclose(res_numba.params, res_numpy.params, rtol=1e-2, atol=1e-2)
