"""Tests for the structured KCBSResult API.

Ensures backward compatibility (tuple unpack) and validates basic
invariants (n_success bounds, status logic).
"""

import numpy as np

from src.kcbs.optimize import kcbs_violation_result, kcbs_violation
from src.kcbs.result import KCBSResult
from src.core.states.basis import dicke_state


def test_kcbs_violation_result_structure():
    np.random.seed(12345)
    rho = dicke_state(np.pi / 4, np.pi / 3, "0")

    res = kcbs_violation_result(rho, n_trials=2)

    # Type & field checks
    assert isinstance(res, KCBSResult)
    assert res.n_trials == 2
    assert 0 <= res.n_success <= res.n_trials

    if res.value is not None:
        assert res.status == "ok"
        assert isinstance(res.value, float)
        assert res.params is not None and res.params.shape == (10,)
    else:
        assert res.status == "fail"
        assert res.params is None

    # Message should always be a non-empty string after recent enhancements
    assert isinstance(res.message, str)
    assert res.message != ""

    # Backward-compatible tuple unpacking
    v, p = res
    assert v == res.value
    assert p is res.params

    # Legacy wrapper equivalence under identical randomness
    np.random.seed(12345)  # reset to reproduce same random inits
    v_old, p_old = kcbs_violation(rho, n_trials=2)

    if v is None:
        assert v_old is None and p_old is None
    else:
        assert v_old is not None and p_old is not None
        assert np.isclose(v_old, v)
        assert p_old.shape == (10,)
