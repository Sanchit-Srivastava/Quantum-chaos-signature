import numpy as np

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


def test_mixed_and_pure_benchmarks_are_feasible_and_replicated():
    mixed = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=5,
        initial_trials=2,
        maximum_trials=5,
    )
    assert mixed.valid
    np.testing.assert_allclose(mixed.score, 5.0 / 3.0, atol=2e-10)

    vector = np.array([1.0, 0.0, 0.0], dtype=complex)
    pure = feasible_kcbs_result(
        np.outer(vector, vector.conj()),
        seed=7,
        initial_trials=3,
        maximum_trials=10,
    )
    assert pure.valid
    np.testing.assert_allclose(pure.score, np.sqrt(5.0), atol=2e-10)
    assert pure.selected.diagnostics.max_unit_error < 1e-10
    assert pure.selected.diagnostics.max_adjacent_overlap < 1e-10
    assert pure.selected.diagnostics.kkt_stationarity < 1e-6
    assert pure.replication_spread < 1e-8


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
    assert first.score == second.score
    np.testing.assert_array_equal(first.params, second.params)


def test_first_block_initializer_matches_the_penalty_optimizer_exactly():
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

    assert candidate.initializer_raw_value == baseline.raw_value
    assert candidate.initializer_penalized_value == baseline.penalized_value
    assert candidate.initializer_penalty == baseline.penalty
    assert (
        candidate.initializer_max_adjacent_overlap
        == baseline.max_adjacent_overlap
    )
