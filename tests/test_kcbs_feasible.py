import numpy as np
import pytest

import src.kcbs.feasible as feasible_module

from src.kcbs.feasible import (
    equality_constraints,
    equality_jacobian,
    feasible_kcbs_result,
    raw_gradient,
    raw_objective,
)
from src.kcbs.optimize import kcbs_violation_result


def _central_difference(function, point, step=1e-6):
    gradient = np.empty(point.size, dtype=float)
    for index in range(point.size):
        forward = point.copy()
        backward = point.copy()
        forward[index] += step
        backward[index] -= step
        gradient[index] = (function(forward) - function(backward)) / (2 * step)
    return gradient


def test_feasible_objective_gradient_matches_finite_difference():
    rng = np.random.default_rng(12)
    point = rng.normal(size=15)
    matrix = rng.normal(size=(3, 3))
    rho = matrix @ matrix.T
    rho /= np.trace(rho)
    numerical = _central_difference(lambda value: raw_objective(value, rho), point)
    np.testing.assert_allclose(raw_gradient(point, rho), numerical, atol=2e-9)


def test_feasible_constraint_jacobian_matches_finite_difference():
    rng = np.random.default_rng(18)
    point = rng.normal(size=15)
    numerical = np.column_stack(
        [
            _central_difference(
                lambda value: equality_constraints(value)[row], point
            )
            for row in range(10)
        ]
    ).T
    np.testing.assert_allclose(equality_jacobian(point), numerical, atol=2e-9)


def test_maximally_mixed_benchmark_is_feasible_and_replicated():
    mixed = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=5,
        initial_trials=2,
        maximum_trials=5,
    )
    assert mixed.valid
    np.testing.assert_allclose(mixed.score, 5.0 / 3.0, atol=2e-10)
    assert mixed.selected.start_index != mixed.confirming.start_index
    assert mixed.replication_spread <= 1e-8


@pytest.mark.parametrize("axis", range(3))
def test_cartesian_pure_benchmarks_reproduce_sqrt5(axis):
    vector = np.zeros(3, dtype=complex)
    vector[axis] = 1.0
    pure = feasible_kcbs_result(
        np.outer(vector, vector.conj()),
        seed=7 + axis,
        initial_trials=3,
        maximum_trials=10,
    )
    assert pure.valid
    np.testing.assert_allclose(pure.score, np.sqrt(5.0), atol=2e-10)
    assert pure.selected.diagnostics.max_unit_error < 1e-10
    assert pure.selected.diagnostics.max_adjacent_overlap < 1e-10
    assert pure.selected.diagnostics.kkt_stationarity < 1e-6
    assert pure.selected.start_index != pure.confirming.start_index
    assert pure.replication_spread <= 1e-8


def test_feasible_policy_is_deterministic():
    vector = np.array([0.3, 0.4j, np.sqrt(0.75)], dtype=complex)
    vector /= np.linalg.norm(vector)
    rho = np.outer(vector, vector.conj())
    first = feasible_kcbs_result(
        rho, seed=91, initial_trials=3, maximum_trials=10
    )
    second = feasible_kcbs_result(
        rho, seed=91, initial_trials=3, maximum_trials=10
    )
    assert first.valid == second.valid
    assert first.failure_code == second.failure_code
    assert first.starts_attempted == second.starts_attempted
    np.testing.assert_allclose(first.score, second.score, rtol=1e-12, atol=1e-12)


def test_first_block_initializer_matches_the_penalty_optimizer_within_tolerance():
    vector = np.array([0.31 + 0.12j, -0.44j, 0.83 - 0.07j], dtype=complex)
    vector /= np.linalg.norm(vector)
    rho = np.outer(vector, vector.conj())
    seed = 314159
    baseline = kcbs_violation_result(
        rho,
        n_trials=5,
        seed=seed,
        profile=False,
        ftol=1e-6,
    )
    candidate = feasible_kcbs_result(
        rho,
        seed=seed,
        initial_trials=5,
        maximum_trials=5,
        initializer_ftol=1e-6,
    )

    np.testing.assert_allclose(
        candidate.initializer_raw_value, baseline.raw_value, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        candidate.initializer_penalized_value,
        baseline.penalized_value,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        candidate.initializer_penalty, baseline.penalty, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        candidate.initializer_max_adjacent_overlap,
        baseline.max_adjacent_overlap,
        rtol=1e-12,
        atol=1e-12,
    )


def test_one_failed_refinement_does_not_discard_other_starts(monkeypatch):
    original = feasible_module.minimize
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic SLSQP failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(feasible_module, "minimize", fail_once)
    result = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=19,
        initial_trials=5,
        maximum_trials=5,
    )

    assert result.valid
    assert result.refinement_successes == 4
    assert result.accepted_starts == 4


def test_one_nonfinite_refinement_does_not_discard_other_starts(monkeypatch):
    original = feasible_module.minimize
    calls = 0

    def return_nonfinite_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = original(*args, **kwargs)
        if calls == 1:
            result.x[:] = np.nan
        return result

    monkeypatch.setattr(feasible_module, "minimize", return_nonfinite_once)
    result = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=19,
        initial_trials=5,
        maximum_trials=5,
    )

    assert result.valid
    assert result.refinement_successes == 4
    assert result.accepted_starts == 4
