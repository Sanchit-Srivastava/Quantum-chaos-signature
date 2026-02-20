"""
Unit tests for the KCBS module.

Tests the KCBS objective and optimization functionality.
"""

import numpy as np
import pytest

from src.kcbs.objective import kcbs_objective
from src.kcbs.optimize import kcbs_violation
from src.core.states.basis import dicke_state


def test_kcbs_objective_module():
    """Test the KCBS objective module."""
    rho = dicke_state(np.pi / 4, np.pi / 3, "0")

    params = (
        np.random.uniform(0, np.pi, 5).tolist()
        + np.random.uniform(0, 2 * np.pi, 5).tolist()
    )
    params = np.array(params)

    result = kcbs_objective(params, rho)
    assert isinstance(result, float), f"Expected float, got {type(result)}"


def test_kcbs_optimize_module():
    """Test the KCBS optimize module."""
    rho = dicke_state(np.pi / 4, np.pi / 3, "0")

    res = kcbs_violation(rho, n_trials=1)
    violation, params = res  # unpack still supported

    if res.value is not None:
        assert isinstance(res.value, float), (
            f"Expected float, got {type(res.value)}"
        )
        assert res.value >= 0, f"Violation should be non-negative, got {res.value}"


def test_numba_available():
    """Ensure the optional Numba module can be imported when installed."""
    pytest.importorskip("numba")
    from src.kcbs.objective_numba import _objective_with_grad_numba

    assert callable(_objective_with_grad_numba)
