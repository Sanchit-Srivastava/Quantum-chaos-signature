"""Feasible KCBS optimization initialized by the penalty solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize

from .optimize import kcbs_violation_result


KCBS_MAXIMUM = float(np.sqrt(5.0))
N_DIRECTIONS = 5
N_COMPONENTS = 3
SelectionRule = Literal["replicated_best", "best_feasible_fixed5"]


def angles_to_directions(params: np.ndarray) -> np.ndarray:
    """Convert five polar and five azimuthal angles to real directions."""

    values = np.asarray(params, dtype=float)
    if values.shape != (10,) or not np.all(np.isfinite(values)):
        raise ValueError("params must be a finite length-10 array")
    theta = values[:N_DIRECTIONS]
    phi = values[N_DIRECTIONS:]
    sin_theta = np.sin(theta)
    return np.column_stack(
        (
            sin_theta * np.cos(phi),
            sin_theta * np.sin(phi),
            np.cos(theta),
        )
    )


def directions_to_angles(directions: np.ndarray) -> np.ndarray:
    """Convert five nonzero real directions to the optimizer angle layout."""

    values = _directions(directions)
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms == 0.0):
        raise ValueError("directions must be nonzero")
    unit = values / norms[:, None]
    theta = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(unit[:, 1], unit[:, 0]), 2.0 * np.pi)
    return np.concatenate((theta, phi))


def _directions(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape == (15,):
        array = array.reshape(N_DIRECTIONS, N_COMPONENTS)
    if array.shape != (N_DIRECTIONS, N_COMPONENTS):
        raise ValueError("directions must have shape (5, 3) or (15,)")
    if not np.all(np.isfinite(array)):
        raise ValueError("directions must be finite")
    return array


def _density_matrix(rho: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rho, dtype=complex)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("rho must be a finite 3 by 3 matrix")
    real = np.real(matrix)
    return 0.5 * (real + real.T)


def raw_value(directions: np.ndarray, rho: np.ndarray) -> float:
    """Evaluate the unpenalized KCBS sum for Cartesian directions."""

    values = _directions(directions)
    matrix = _density_matrix(rho)
    return float(np.einsum("ij,jk,ik->", values, matrix, values))


def raw_objective(flat_directions: np.ndarray, rho: np.ndarray) -> float:
    """Return the negative raw KCBS sum for a minimizer."""

    return -raw_value(flat_directions, rho)


def raw_gradient(flat_directions: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Return the analytic gradient of :func:`raw_objective`."""

    values = _directions(flat_directions)
    matrix = _density_matrix(rho)
    return (-2.0 * (matrix @ values.T).T).reshape(15)


def equality_constraints(flat_directions: np.ndarray) -> np.ndarray:
    """Return five unit residuals and five adjacent dot products."""

    values = _directions(flat_directions)
    unit = np.einsum("ij,ij->i", values, values) - 1.0
    adjacent = np.einsum("ij,ij->i", values, np.roll(values, -1, axis=0))
    return np.concatenate((unit, adjacent))


def equality_jacobian(flat_directions: np.ndarray) -> np.ndarray:
    """Return the analytic 10 by 15 equality-constraint Jacobian."""

    values = _directions(flat_directions)
    jacobian = np.zeros((10, 15), dtype=float)
    for index in range(N_DIRECTIONS):
        next_index = (index + 1) % N_DIRECTIONS
        current = slice(3 * index, 3 * (index + 1))
        following = slice(3 * next_index, 3 * (next_index + 1))
        jacobian[index, current] = 2.0 * values[index]
        jacobian[N_DIRECTIONS + index, current] = values[next_index]
        jacobian[N_DIRECTIONS + index, following] = values[index]
    return jacobian


@dataclass(frozen=True)
class FeasibleDiagnostics:
    """Externally evaluated score, constraints, and stationarity."""

    score: float
    max_unit_error: float
    max_adjacent_overlap: float
    kkt_stationarity: float
    jacobian_rank: int
    smallest_singular_value: float
    condition_number: float
    overshoot: float


def constraint_diagnostics(
    directions: np.ndarray, rho: np.ndarray
) -> FeasibleDiagnostics:
    """Evaluate the constrained endpoint independently of the solver status."""

    values = _directions(directions)
    constraints = equality_constraints(values)
    jacobian = equality_jacobian(values)
    singular_values = np.linalg.svd(jacobian, compute_uv=False)
    smallest = float(singular_values[-1])
    condition = (
        float(singular_values[0] / smallest) if smallest > 0.0 else float("inf")
    )
    gradient = raw_gradient(values, rho)
    multipliers, *_ = np.linalg.lstsq(jacobian.T, -gradient, rcond=None)
    stationarity = gradient + jacobian.T @ multipliers
    score = raw_value(values, rho)
    return FeasibleDiagnostics(
        score=score,
        max_unit_error=float(np.max(np.abs(constraints[:N_DIRECTIONS]))),
        max_adjacent_overlap=float(
            np.max(np.abs(constraints[N_DIRECTIONS:]))
        ),
        kkt_stationarity=float(np.max(np.abs(stationarity))),
        jacobian_rank=int(np.linalg.matrix_rank(jacobian)),
        smallest_singular_value=smallest,
        condition_number=condition,
        overshoot=float(max(0.0, score - KCBS_MAXIMUM)),
    )


@dataclass(frozen=True)
class FeasibleBranch:
    """One accepted constrained branch."""

    start_index: int
    directions: np.ndarray
    diagnostics: FeasibleDiagnostics
    conditioning_clean: bool


@dataclass(frozen=True)
class FeasibleKCBSResult:
    """Compact result from deterministic penalty starts and SLSQP refinement."""

    valid: bool
    selected: FeasibleBranch | None
    confirming: FeasibleBranch | None
    initializer_raw_value: float
    initializer_penalized_value: float
    initializer_penalty: float
    initializer_max_adjacent_overlap: float
    initializer_successes: int
    refinement_successes: int
    accepted_starts: int
    starts_attempted: int
    replication_spread: float
    failure_code: str
    best_minus_second_best_score_gap: float = float("nan")

    @property
    def score(self) -> float | None:
        if not self.valid or self.selected is None:
            return None
        return self.selected.diagnostics.score

    @property
    def params(self) -> np.ndarray | None:
        if not self.valid or self.selected is None:
            return None
        return directions_to_angles(self.selected.directions)


def _validate_policy(
    *,
    initial_trials: int,
    maximum_trials: int,
    selection_rule: SelectionRule,
    retry_block_size: int,
    initializer_ftol: float,
    constrained_ftol: float,
    constrained_maxiter: int,
    feasibility_tolerance: float,
    stationarity_tolerance: float,
    bound_tolerance: float,
    replication_tolerance: float,
    minimum_replicates: int,
    smallest_singular_value_guard: float,
    condition_number_guard: float,
) -> None:
    if initial_trials < 1:
        raise ValueError("initial_trials must be at least 1")
    if maximum_trials < initial_trials:
        raise ValueError("maximum_trials cannot be smaller than initial_trials")
    if selection_rule not in {"replicated_best", "best_feasible_fixed5"}:
        raise ValueError("unknown feasible KCBS selection rule")
    if selection_rule == "best_feasible_fixed5" and (
        initial_trials != 5 or maximum_trials != 5
    ):
        raise ValueError(
            "best_feasible_fixed5 requires exactly five initial and maximum trials"
        )
    if retry_block_size < 1:
        raise ValueError("retry_block_size must be at least 1")
    if constrained_maxiter < 1:
        raise ValueError("constrained_maxiter must be positive")
    if selection_rule == "replicated_best" and minimum_replicates < 2:
        raise ValueError("minimum_replicates must be at least 2")
    positive = (
        initializer_ftol,
        constrained_ftol,
        feasibility_tolerance,
        stationarity_tolerance,
        smallest_singular_value_guard,
        condition_number_guard,
    )
    if selection_rule == "replicated_best":
        positive = (*positive, replication_tolerance)
    if any(not np.isfinite(value) or value <= 0.0 for value in positive):
        raise ValueError("policy tolerances and guards must be positive and finite")
    if not np.isfinite(bound_tolerance) or bound_tolerance < 0.0:
        raise ValueError("bound_tolerance must be finite and nonnegative")


def _start_table(seed: int, count: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    starts = np.empty((count, 10), dtype=float)
    for index in range(count):
        starts[index, :5] = rng.uniform(0.0, np.pi, 5)
        starts[index, 5:] = rng.uniform(0.0, 2.0 * np.pi, 5)
    return starts


def _initializer_diagnostics(
    endpoint: np.ndarray, rho: np.ndarray
) -> tuple[float, float, float, float]:
    directions = angles_to_directions(endpoint)
    rho_directions = (np.asarray(rho, dtype=complex) @ directions.T).T
    score = float(np.real(np.einsum("ij,ij->", directions, rho_directions)))
    adjacent = np.einsum(
        "ij,ij->i", directions, np.roll(directions, -1, axis=0)
    )
    residual = float(np.sum(adjacent**2))
    penalty = 1000.0 * residual
    return score, score - penalty, penalty, float(np.max(np.abs(adjacent)))


def _refine_endpoint(
    endpoint: np.ndarray,
    rho: np.ndarray,
    *,
    ftol: float,
    maxiter: int,
) -> tuple[bool, np.ndarray, FeasibleDiagnostics] | None:
    try:
        initial = angles_to_directions(endpoint).reshape(15)
        result = minimize(
            raw_objective,
            initial,
            args=(_density_matrix(rho),),
            method="SLSQP",
            jac=raw_gradient,
            constraints={
                "type": "eq",
                "fun": equality_constraints,
                "jac": equality_jacobian,
            },
            options={"ftol": float(ftol), "maxiter": int(maxiter), "disp": False},
        )
        directions = _directions(np.asarray(result.x, dtype=float)).copy()
        diagnostics = constraint_diagnostics(directions, rho)
    except Exception:
        # One failed numerical start must not discard independent valid starts.
        return None
    return bool(result.success), directions, diagnostics


def feasible_kcbs_result(
    rho: np.ndarray,
    *,
    seed: int,
    initial_trials: int = 5,
    maximum_trials: int = 20,
    selection_rule: SelectionRule = "replicated_best",
    retry_block_size: int = 5,
    initializer_ftol: float = 1e-6,
    constrained_ftol: float = 1e-12,
    constrained_maxiter: int = 1000,
    feasibility_tolerance: float = 1e-10,
    stationarity_tolerance: float = 1e-6,
    bound_tolerance: float = 1e-9,
    replication_tolerance: float = 1e-8,
    minimum_replicates: int = 2,
    smallest_singular_value_guard: float = 1e-8,
    condition_number_guard: float = 1e8,
) -> FeasibleKCBSResult:
    """Return a feasible result selected by the requested deterministic rule."""

    _validate_policy(
        initial_trials=initial_trials,
        maximum_trials=maximum_trials,
        selection_rule=selection_rule,
        retry_block_size=retry_block_size,
        initializer_ftol=initializer_ftol,
        constrained_ftol=constrained_ftol,
        constrained_maxiter=constrained_maxiter,
        feasibility_tolerance=feasibility_tolerance,
        stationarity_tolerance=stationarity_tolerance,
        bound_tolerance=bound_tolerance,
        replication_tolerance=replication_tolerance,
        minimum_replicates=minimum_replicates,
        smallest_singular_value_guard=smallest_singular_value_guard,
        condition_number_guard=condition_number_guard,
    )
    penalty_matrix = np.asarray(rho, dtype=complex)
    matrix = _density_matrix(penalty_matrix)
    starts = _start_table(seed, maximum_trials)
    branches: list[FeasibleBranch] = []
    initializer_candidates: list[tuple[float, float, float, float, int]] = []
    initializer_successes = 0
    finite_endpoints = 0
    refinement_successes = 0
    attempted = 0
    selected = confirming = second_best = maximum = None

    block_stop = initial_trials
    while attempted < maximum_trials:
        block_stop = min(block_stop, maximum_trials)
        for start_index in range(attempted, block_stop):
            initializer = kcbs_violation_result(
                penalty_matrix,
                n_trials=1,
                x0=starts[start_index],
                profile=False,
                use_gradient=True,
                seed=int(seed),
                ftol=initializer_ftol,
            )
            success = bool(initializer.trial_success and initializer.trial_success[0])
            initializer_successes += int(success)
            endpoint = (
                initializer.trial_terminal_params[0]
                if initializer.trial_terminal_params
                else None
            )
            if endpoint is None:
                continue
            endpoint = np.asarray(endpoint, dtype=float)
            if endpoint.shape != (10,) or not np.all(np.isfinite(endpoint)):
                continue
            finite_endpoints += 1
            if success and all(
                value is not None
                for value in (
                    initializer.raw_value,
                    initializer.penalized_value,
                    initializer.penalty,
                    initializer.max_adjacent_overlap,
                )
            ):
                initial_raw = float(initializer.raw_value)
                initial_penalized = float(initializer.penalized_value)
                penalty = float(initializer.penalty)
                initial_overlap = float(initializer.max_adjacent_overlap)
            else:
                initial_raw, initial_penalized, penalty, initial_overlap = (
                    _initializer_diagnostics(endpoint, penalty_matrix)
                )
            if success and start_index < initial_trials:
                initializer_candidates.append(
                    (
                        initial_penalized,
                        initial_raw,
                        penalty,
                        initial_overlap,
                        start_index,
                    )
                )
            refined = _refine_endpoint(
                endpoint,
                matrix,
                ftol=constrained_ftol,
                maxiter=constrained_maxiter,
            )
            if refined is None:
                continue
            refined_success, directions, diagnostics = refined
            refinement_successes += int(refined_success)
            finite = np.all(
                np.isfinite(
                    (
                        diagnostics.score,
                        diagnostics.max_unit_error,
                        diagnostics.max_adjacent_overlap,
                        diagnostics.kkt_stationarity,
                        diagnostics.smallest_singular_value,
                        diagnostics.overshoot,
                    )
                )
            ) and np.all(np.isfinite(directions))
            accepted = bool(
                refined_success
                and finite
                and np.isfinite(diagnostics.condition_number)
                and diagnostics.max_unit_error <= feasibility_tolerance
                and diagnostics.max_adjacent_overlap <= feasibility_tolerance
                and diagnostics.kkt_stationarity <= stationarity_tolerance
                and diagnostics.jacobian_rank == 10
                and diagnostics.overshoot <= bound_tolerance
            )
            if not accepted:
                continue
            conditioning_clean = bool(
                diagnostics.smallest_singular_value
                >= smallest_singular_value_guard
                and diagnostics.condition_number <= condition_number_guard
            )
            branches.append(
                FeasibleBranch(
                    start_index=start_index,
                    directions=directions,
                    diagnostics=diagnostics,
                    conditioning_clean=conditioning_clean,
                )
            )

        attempted = block_stop
        if branches:
            ranked = sorted(
                branches,
                key=lambda branch: (-branch.diagnostics.score, branch.start_index),
            )
            maximum = ranked[0]
            conditioning_clean = [
                branch for branch in ranked if branch.conditioning_clean
            ]
            if selection_rule == "best_feasible_fixed5":
                if conditioning_clean:
                    selected = conditioning_clean[0]
                    second_best = (
                        conditioning_clean[1]
                        if len(conditioning_clean) >= 2
                        else None
                    )
                break
            replicated = [
                branch
                for branch in ranked
                if branch.conditioning_clean
                and abs(branch.diagnostics.score - maximum.diagnostics.score)
                <= replication_tolerance
            ]
            if len(replicated) >= minimum_replicates:
                selected, confirming = replicated[:2]
                break
        block_stop += retry_block_size

    if initializer_candidates:
        best_initializer = max(
            initializer_candidates, key=lambda item: (item[0], -item[4])
        )
        (
            initializer_penalized,
            initializer_raw,
            initializer_penalty,
            initializer_overlap,
            _,
        ) = best_initializer
    else:
        initializer_raw = initializer_penalized = float("nan")
        initializer_penalty = initializer_overlap = float("nan")

    conditioning_clean_starts = sum(branch.conditioning_clean for branch in branches)
    valid = selected is not None and (
        selection_rule == "best_feasible_fixed5" or confirming is not None
    )
    if valid:
        failure_code = "ok"
        if confirming is not None:
            replication_spread = abs(
                selected.diagnostics.score - confirming.diagnostics.score
            )
        else:
            replication_spread = float("nan")
    elif finite_endpoints == 0:
        failure_code = "no_finite_initializer_endpoint"
        replication_spread = float("nan")
    elif not branches:
        failure_code = "no_accepted_feasible_branch"
        replication_spread = float("nan")
    elif conditioning_clean_starts == 0:
        failure_code = "conditioning_review_required"
        replication_spread = float("nan")
    else:
        failure_code = "maximum_not_replicated"
        replication_spread = float("nan")

    best_minus_second_best_score_gap = (
        float(selected.diagnostics.score - second_best.diagnostics.score)
        if selected is not None and second_best is not None
        else float("nan")
    )

    return FeasibleKCBSResult(
        valid=valid,
        selected=selected,
        confirming=confirming,
        initializer_raw_value=float(initializer_raw),
        initializer_penalized_value=float(initializer_penalized),
        initializer_penalty=float(initializer_penalty),
        initializer_max_adjacent_overlap=float(initializer_overlap),
        initializer_successes=initializer_successes,
        refinement_successes=refinement_successes,
        accepted_starts=conditioning_clean_starts,
        starts_attempted=attempted,
        replication_spread=float(replication_spread),
        best_minus_second_best_score_gap=best_minus_second_best_score_gap,
        failure_code=failure_code,
    )


__all__ = [
    "KCBS_MAXIMUM",
    "FeasibleBranch",
    "FeasibleDiagnostics",
    "FeasibleKCBSResult",
    "SelectionRule",
    "angles_to_directions",
    "constraint_diagnostics",
    "directions_to_angles",
    "equality_constraints",
    "equality_jacobian",
    "feasible_kcbs_result",
    "raw_gradient",
    "raw_objective",
    "raw_value",
]
