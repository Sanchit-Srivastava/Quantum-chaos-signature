"""Tests for the structured KCBSResult API.

Ensures backward compatibility (tuple unpack) and validates basic
invariants (n_success bounds, status logic).
"""

from types import SimpleNamespace

import numpy as np
import pytest

from src.kcbs import optimize as kcbs_opt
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
        assert res.raw_value is not None
        assert res.orthogonality_residual is not None
        assert res.penalty is not None
        assert np.isclose(res.value, res.raw_value - res.penalty, atol=1e-8)
        assert res.penalized_value == res.value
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


def test_warm_start_is_used_once_then_seeded_random_starts(monkeypatch):
    """A warm start should not replace the remaining multi-start trials."""
    starts = []

    def fake_minimize(_objective, initial_params, *args, **kwargs):
        del args, kwargs
        start = np.asarray(initial_params, dtype=float).copy()
        starts.append(start)
        return SimpleNamespace(
            success=True,
            fun=-1.0,
            x=start,
            status=0,
            message="converged",
            nit=1,
            nfev=2,
            njev=2,
        )

    monkeypatch.setattr(kcbs_opt, "minimize", fake_minimize)
    monkeypatch.setattr(kcbs_opt, "_HAS_NUMBA", False)

    x0 = np.linspace(0.0, 1.0, 10)
    rho = np.eye(3) / 3.0
    result = kcbs_opt.kcbs_violation_result(
        rho, n_trials=3, x0=x0, seed=2468, profile=False
    )

    rng = np.random.default_rng(2468)
    expected_starts = [x0]
    for _ in range(2):
        expected_starts.append(
            np.concatenate(
                [rng.uniform(0, np.pi, 5), rng.uniform(0, 2 * np.pi, 5)]
            )
        )

    assert len(starts) == 3
    assert len(result.trial_starts) == 3
    for actual, expected in zip(starts, expected_starts):
        assert np.array_equal(actual, expected)
    for actual, expected in zip(result.trial_starts, expected_starts):
        assert np.array_equal(actual, expected)
    assert not np.array_equal(starts[1], x0)
    assert not np.array_equal(starts[2], x0)


def test_result_exposes_raw_value_penalty_and_optimizer_diagnostics(monkeypatch):
    """KCBSResult should distinguish the raw sum from the legacy score."""
    params = np.zeros(10)
    rho = np.eye(3) / 3.0
    raw_value = 5.0 / 3.0
    orthogonality_residual = 5.0
    penalty = 1000.0 * orthogonality_residual
    penalized_value = raw_value - penalty

    def fake_minimize(_objective, initial_params, *args, **kwargs):
        del initial_params, args, kwargs
        return SimpleNamespace(
            success=True,
            fun=-penalized_value,
            x=params.copy(),
            status=0,
            message="test convergence",
            nit=12,
            nfev=34,
            njev=13,
        )

    monkeypatch.setattr(kcbs_opt, "minimize", fake_minimize)
    monkeypatch.setattr(kcbs_opt, "_HAS_NUMBA", False)

    result = kcbs_opt.kcbs_violation_result(
        rho, n_trials=1, seed=7, profile=False
    )

    assert np.isclose(result.value, penalized_value)
    assert np.isclose(result.penalized_value, penalized_value)
    assert np.isclose(result.raw_value, raw_value)
    assert result.orthogonality_residual == orthogonality_residual
    assert result.penalty == penalty
    assert result.penalty_weight == 1000.0
    assert result.max_adjacent_overlap == 1.0
    assert result.optimizer_status == 0
    assert result.optimizer_message == "test convergence"
    assert result.optimizer_nit == 12
    assert result.optimizer_nfev == 34
    assert result.optimizer_njev == 13

    payload = result.to_dict()
    assert np.isclose(payload["value"], penalized_value)
    assert np.isclose(payload["penalized_value"], penalized_value)
    assert np.isclose(payload["raw_value"], raw_value)
    assert payload["orthogonality_residual"] == orthogonality_residual
    assert payload["penalty"] == penalty
    assert payload["optimizer_nfev"] == 34


def test_optional_numba_loader_handles_missing_dependency(monkeypatch):
    """The optimizer should retain its NumPy path when Numba is unavailable."""

    def missing_numba(_module_name, package=None):
        del package
        raise ModuleNotFoundError("No module named 'numba'", name="numba")

    monkeypatch.setattr(kcbs_opt.importlib, "import_module", missing_numba)

    assert kcbs_opt._load_numba_objective() is None


def test_failed_trials_retain_finite_terminal_parameters(monkeypatch):
    endpoint = np.linspace(0.0, 1.0, 10)

    def fake_minimize(_objective, initial_params, *args, **kwargs):
        del initial_params, args, kwargs
        return SimpleNamespace(
            success=False,
            fun=-1.0,
            x=endpoint.copy(),
            status=1,
            message="iteration limit",
            nit=2,
            nfev=3,
            njev=2,
        )

    monkeypatch.setattr(kcbs_opt, "minimize", fake_minimize)
    monkeypatch.setattr(kcbs_opt, "_HAS_NUMBA", False)
    result = kcbs_opt.kcbs_violation_result(
        np.eye(3) / 3.0, n_trials=1, seed=4, profile=False
    )

    assert result.status == "fail"
    assert result.trial_success == (False,)
    np.testing.assert_array_equal(result.trial_terminal_params[0], endpoint)
    payload = result.to_dict(include_starts=True)
    assert payload["trial_terminal_params"] == [endpoint.tolist()]


@pytest.mark.parametrize("use_gradient", [True, False])
def test_ftol_is_validated_and_forwarded_to_both_optimizer_paths(
    monkeypatch, use_gradient
):
    """Both L-BFGS-B paths should receive the requested tolerance."""
    seen_options = []

    def fake_minimize(_objective, initial_params, *args, **kwargs):
        del args
        seen_options.append(kwargs["options"])
        return SimpleNamespace(
            success=True,
            fun=-1.0,
            x=np.asarray(initial_params, dtype=float),
            status=0,
            message="converged",
            nit=1,
            nfev=2,
            njev=2,
        )

    monkeypatch.setattr(kcbs_opt, "minimize", fake_minimize)
    monkeypatch.setattr(kcbs_opt, "_HAS_NUMBA", False)

    kcbs_opt.kcbs_violation_result(
        np.eye(3) / 3.0,
        n_trials=1,
        profile=False,
        use_gradient=use_gradient,
        ftol=2.5e-7,
    )

    assert seen_options == [
        {"maxiter": 500 if use_gradient else 1000, "ftol": 2.5e-7}
    ]

    for invalid_ftol in (0.0, -1e-6, np.inf, np.nan):
        with pytest.raises(ValueError, match="ftol must be a positive finite number"):
            kcbs_opt.kcbs_violation_result(
                np.eye(3) / 3.0, n_trials=1, ftol=invalid_ftol
            )
