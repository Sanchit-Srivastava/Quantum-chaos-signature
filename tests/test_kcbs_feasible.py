from types import SimpleNamespace

import numpy as np
import pytest

import src.kcbs.feasible as feasible_module
import src.kcbs.optimize as optimize_module

from src.kcbs.feasible import (
    FeasibleDiagnostics,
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


def _capture_initializer_starts(monkeypatch):
    starts = []

    def fake_initializer(_rho, *, x0, **_kwargs):
        endpoint = np.asarray(x0, dtype=float).copy()
        starts.append(endpoint)
        return SimpleNamespace(
            trial_success=(True,),
            trial_terminal_params=(endpoint,),
            raw_value=2.0,
            penalized_value=1.9,
            penalty=0.1,
            max_adjacent_overlap=0.01,
        )

    monkeypatch.setattr(feasible_module, "kcbs_violation_result", fake_initializer)
    return starts


def _accepted_refinement(score, *, smallest_singular_value=1.0):
    directions = np.tile(np.array([1.0, 0.0, 0.0]), (5, 1))
    diagnostics = FeasibleDiagnostics(
        score=float(score),
        max_unit_error=0.0,
        max_adjacent_overlap=0.0,
        kkt_stationarity=0.0,
        jacobian_rank=10,
        smallest_singular_value=smallest_singular_value,
        condition_number=(
            1.0 if smallest_singular_value >= 1e-8 else 1e9
        ),
        overshoot=0.0,
    )
    return True, directions, diagnostics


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


def test_best_feasible_fixed5_uses_exactly_the_existing_five_starts(monkeypatch):
    monkeypatch.setattr(
        optimize_module,
        "minimize",
        lambda _fun, x0, **_kwargs: SimpleNamespace(
            success=True,
            x=np.asarray(x0, dtype=float),
            fun=0.0,
            status=0,
            message="synthetic success",
            nit=0,
            nfev=1,
            njev=1,
        ),
    )
    existing = kcbs_violation_result(
        np.eye(3) / 3.0,
        n_trials=5,
        seed=123,
        profile=False,
    )
    captured = _capture_initializer_starts(monkeypatch)
    refinements = 0

    def fail_refinement(*_args, **_kwargs):
        nonlocal refinements
        refinements += 1
        return None

    monkeypatch.setattr(feasible_module, "_refine_endpoint", fail_refinement)

    result = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=123,
        initial_trials=5,
        maximum_trials=5,
        selection_rule="best_feasible_fixed5",
    )

    assert result.valid is False
    assert result.failure_code == "no_accepted_feasible_branch"
    assert result.starts_attempted == 5
    assert len(captured) == 5
    assert refinements == 5
    np.testing.assert_array_equal(
        np.asarray(captured), np.asarray(existing.trial_starts)
    )


def test_best_feasible_fixed5_accepts_the_largest_without_a_duplicate(monkeypatch):
    _capture_initializer_starts(monkeypatch)
    scores = iter([2.2, 2.1, 2.0, 1.9, 1.8])
    monkeypatch.setattr(
        feasible_module,
        "_refine_endpoint",
        lambda *_a, **_k: _accepted_refinement(next(scores)),
    )

    result = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=456,
        initial_trials=5,
        maximum_trials=5,
        selection_rule="best_feasible_fixed5",
    )

    assert result.valid
    assert result.starts_attempted == 5
    assert result.accepted_starts == 5
    assert result.selected.start_index == 0
    assert result.confirming is None
    assert np.isnan(result.replication_spread)
    assert result.score == pytest.approx(2.2)
    assert result.best_minus_second_best_score_gap == pytest.approx(0.1)


def test_best_feasible_fixed5_accepts_one_qualified_start(monkeypatch):
    _capture_initializer_starts(monkeypatch)
    refinements = iter(
        [_accepted_refinement(2.2), None, None, None, None]
    )
    monkeypatch.setattr(
        feasible_module,
        "_refine_endpoint",
        lambda *_a, **_k: next(refinements),
    )

    result = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=654,
        initial_trials=5,
        maximum_trials=5,
        selection_rule="best_feasible_fixed5",
    )

    assert result.valid
    assert result.starts_attempted == 5
    assert result.accepted_starts == 1
    assert result.score == pytest.approx(2.2)
    assert np.isnan(result.best_minus_second_best_score_gap)


def test_best_feasible_fixed5_skips_a_higher_conditioning_flagged_branch(
    monkeypatch,
):
    _capture_initializer_starts(monkeypatch)
    refinements = iter(
        [
            _accepted_refinement(2.2, smallest_singular_value=1e-9),
            _accepted_refinement(2.1),
            _accepted_refinement(2.0),
            _accepted_refinement(1.9),
            _accepted_refinement(1.8),
        ]
    )
    monkeypatch.setattr(
        feasible_module,
        "_refine_endpoint",
        lambda *_a, **_k: next(refinements),
    )

    result = feasible_kcbs_result(
        np.eye(3) / 3.0,
        seed=789,
        initial_trials=5,
        maximum_trials=5,
        selection_rule="best_feasible_fixed5",
    )

    assert result.valid
    assert result.accepted_starts == 4
    assert result.selected.start_index == 1
    assert result.score == pytest.approx(2.1)
    assert result.best_minus_second_best_score_gap == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("rho", "target"),
    [
        (np.diag([1.0, 0.0, 0.0]).astype(complex), np.sqrt(5.0)),
        (np.eye(3, dtype=complex) / 3.0, 5.0 / 3.0),
    ],
)
def test_best_feasible_fixed5_preserves_known_state_values(rho, target):
    result = feasible_kcbs_result(
        rho,
        seed=2026,
        initial_trials=5,
        maximum_trials=5,
        selection_rule="best_feasible_fixed5",
    )

    assert result.valid
    np.testing.assert_allclose(result.score, target, atol=2e-10)
    assert result.selected.diagnostics.max_adjacent_overlap < 1e-10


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
