"""Mean-based hybrid contextuality field used in the May 2026 submission."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .metrics import (
    HybridSettings,
    KCBSSettings,
    derive_seed,
    hybrid_components,
    normalized_violation,
    require_complete_optimization,
    scalar_summary,
)


BASE_GRID_METRICS = (
    "hybrid_mean",
    "hybrid_std",
    "mean_beta",
    "std_beta",
    "return_mean",
    "return_decay",
    "pair_strength",
    "alt_strength",
    "regularity",
    "irregularity",
    "min_pair_diff",
    "diff_mean",
    "diff_std",
    "optimizer_success_fraction",
    "max_adjacent_overlap",
    "mean_penalty",
)
FEASIBLE_GRID_METRICS = (
    "hybrid_initializer_raw",
    "hybrid_initializer_penalized",
    "hybrid_penalty_gate_raw",
    "hybrid_selected_initializer_raw",
    "initializer_gate_valid_fraction",
    "maximum_feasible_unit_error",
    "maximum_feasible_kkt_stationarity",
    "maximum_feasible_overshoot",
    "maximum_replication_spread",
    "mean_starts_attempted",
    "mean_accepted_starts",
    "mean_refinement_successes",
    "mean_conditioning_clean_starts",
)
GRID_METRICS = BASE_GRID_METRICS + FEASIBLE_GRID_METRICS

TIME_SERIES_METRICS = {
    "beta_series": "beta",
    "return_probabilities": "return_probabilities",
    "raw_scores": "raw_values",
    "penalized_scores": "penalized_values",
    "orthogonality_penalties": "penalties",
    "adjacent_overlaps": "max_adjacent_overlaps",
    "optimizer_successes": "optimizer_successes",
    "valid_mask": "valid",
}
FEASIBLE_TIME_SERIES_METRICS = {
    "unclipped_beta_series": "unclipped_beta",
    "beta_roundoff_clamped": "beta_roundoff_clamped",
    "feasible_scores": "feasible_values",
    "feasible_unit_errors": "feasible_unit_errors",
    "feasible_adjacent_overlaps": "feasible_adjacent_overlaps",
    "feasible_kkt_stationarity": "feasible_kkt_stationarity",
    "feasible_jacobian_ranks": "feasible_jacobian_ranks",
    "feasible_condition_numbers": "feasible_condition_numbers",
    "feasible_overshoots": "feasible_overshoots",
    "replication_spreads": "replication_spreads",
    "starts_attempted": "starts_attempted",
    "finite_endpoints": "finite_endpoints",
    "accepted_starts": "accepted_starts",
    "refinement_successes": "refinement_successes",
    "conditioning_clean_starts": "conditioning_clean_starts",
    "selected_initializer_raw_scores": "selected_initializer_raw_values",
    "selected_initializer_penalized_scores": (
        "selected_initializer_penalized_values"
    ),
    "selected_initializer_adjacent_overlaps": (
        "selected_initializer_adjacent_overlaps"
    ),
    "selected_initializer_start_indices": "selected_initializer_start_indices",
    "selected_initializer_success": "selected_initializer_success",
    "best_refined_start_indices": "best_refined_start_indices",
    "best_refined_solver_success": "best_refined_solver_success",
    "initializer_gate_valid_mask": "initializer_gate_valid",
    "failure_codes": "failure_codes",
}
TIME_SERIES_DTYPES = {
    "beta_series": np.float32,
    "return_probabilities": np.float32,
    "raw_scores": np.float32,
    "penalized_scores": np.float32,
    "orthogonality_penalties": np.float32,
    "adjacent_overlaps": np.float32,
    "optimizer_successes": np.int16,
    "valid_mask": bool,
}
FEASIBLE_TIME_SERIES_DTYPES = {
    "unclipped_beta_series": np.float32,
    "beta_roundoff_clamped": bool,
    "feasible_scores": np.float64,
    "feasible_unit_errors": np.float32,
    "feasible_adjacent_overlaps": np.float32,
    "feasible_kkt_stationarity": np.float32,
    "feasible_jacobian_ranks": np.int8,
    "feasible_condition_numbers": np.float32,
    "feasible_overshoots": np.float32,
    "replication_spreads": np.float32,
    "starts_attempted": np.int16,
    "finite_endpoints": np.int16,
    "accepted_starts": np.int16,
    "refinement_successes": np.int16,
    "conditioning_clean_starts": np.int16,
    "selected_initializer_raw_scores": np.float32,
    "selected_initializer_penalized_scores": np.float32,
    "selected_initializer_adjacent_overlaps": np.float32,
    "selected_initializer_start_indices": np.int16,
    "selected_initializer_success": bool,
    "best_refined_start_indices": np.int16,
    "best_refined_solver_success": bool,
    "initializer_gate_valid_mask": bool,
    "failure_codes": np.uint8,
}

FAILURE_CODES = {
    "ok": 0,
    "penalty_gate_rejected": 1,
    "no_finite_initializer_endpoint": 2,
    "no_accepted_feasible_branch": 3,
    "conditioning_review_required": 4,
    "maximum_not_replicated": 5,
}


@dataclass
class KCBSObservation:
    """One optimized KCBS value and its numerical diagnostics."""

    score: float
    beta: float
    unclipped_beta: float
    beta_roundoff_clamped: bool
    raw_value: float
    penalized_value: float
    penalty: float
    max_adjacent_overlap: float
    initializer_max_adjacent_overlap: float
    n_success: int
    finite_endpoints: int
    accepted_starts: int
    refinement_successes: int
    conditioning_clean_starts: int
    starts_attempted: int
    valid: bool
    params: np.ndarray | None
    feasible_value: float
    feasible_unit_error: float
    feasible_adjacent_overlap: float
    feasible_kkt_stationarity: float
    feasible_jacobian_rank: int
    feasible_condition_number: float
    feasible_overshoot: float
    replication_spread: float
    selected_initializer_raw_value: float
    selected_initializer_penalized_value: float
    selected_initializer_adjacent_overlap: float
    selected_initializer_start_index: int
    selected_initializer_success: bool
    best_refined_start_index: int
    best_refined_solver_success: bool
    failure_code: int


def cumulative_unitaries(unitary: np.ndarray, n_steps: int) -> np.ndarray:
    """Return ``U, U**2, ..., U**n_steps`` as one array."""

    matrix = np.asarray(unitary, dtype=complex)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("unitary must be a square matrix")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")

    powers = np.empty((n_steps, *matrix.shape), dtype=complex)
    current = np.eye(matrix.shape[0], dtype=complex)
    for index in range(n_steps):
        current = matrix @ current
        powers[index] = current
    return powers


def coherent_state_vector(theta: float, phi: float) -> np.ndarray:
    """Return the normalized spin-1 coherent-state vector."""

    from src.qkt.scs_states import scs

    rho = np.asarray(scs(float(theta), float(phi)), dtype=complex)
    eigenvalues, eigenvectors = np.linalg.eigh(rho)
    state = eigenvectors[:, int(np.argmax(eigenvalues))]
    return state / np.linalg.norm(state)


def evaluate_kcbs_state(
    rho: np.ndarray,
    settings: KCBSSettings,
    *,
    seed: int,
    x0: np.ndarray | None = None,
) -> KCBSObservation:
    """Optimize one state without replacing failures by a classical score."""

    matrix = np.asarray(rho, dtype=complex)
    if settings.constraint_policy == "feasible_slsqp":
        from src.kcbs.feasible import KCBS_MAXIMUM, feasible_kcbs_result

        result = feasible_kcbs_result(
            matrix,
            seed=int(seed),
            initial_trials=settings.n_trials,
            maximum_trials=settings.maximum_trials,
            retry_block_size=settings.retry_block_size,
            initializer_ftol=settings.optimizer_ftol,
            constrained_ftol=settings.constrained_ftol,
            constrained_maxiter=settings.constrained_maxiter,
            feasibility_tolerance=settings.feasibility_tolerance,
            stationarity_tolerance=settings.stationarity_tolerance,
            bound_tolerance=settings.bound_tolerance,
            replication_tolerance=settings.replication_tolerance,
            minimum_replicates=settings.minimum_replicates,
            smallest_singular_value_guard=(
                settings.smallest_singular_value_guard
            ),
            condition_number_guard=settings.condition_number_guard,
        )
        branch = result.selected if result.valid else result.maximum
        diagnostics = (
            branch.diagnostics
            if branch is not None
            else result.best_refined_diagnostics
        )
        feasible_value = (
            float(diagnostics.score) if diagnostics is not None else float("nan")
        )
        score = feasible_value
        valid = bool(result.valid and np.isfinite(score))
        unclipped_beta = (
            normalized_violation(
                score,
                threshold_offset=settings.beta_threshold_offset,
                clip=False,
            )
            if valid
            else float("nan")
        )
        roundoff_clamped = bool(
            valid
            and unclipped_beta > 1.0
            and score <= KCBS_MAXIMUM + settings.bound_tolerance
        )
        beta = min(unclipped_beta, 1.0) if roundoff_clamped else unclipped_beta
        params = result.params
        selected_initializer = result.selected
        return KCBSObservation(
            score=score,
            beta=float(beta),
            unclipped_beta=float(unclipped_beta),
            beta_roundoff_clamped=roundoff_clamped,
            raw_value=result.initializer_raw_value,
            penalized_value=result.initializer_penalized_value,
            penalty=result.initializer_penalty,
            max_adjacent_overlap=(
                float(diagnostics.max_adjacent_overlap)
                if diagnostics is not None
                else float("nan")
            ),
            initializer_max_adjacent_overlap=(
                result.initializer_max_adjacent_overlap
            ),
            n_success=result.initializer_successes,
            finite_endpoints=result.finite_endpoints,
            accepted_starts=result.accepted_starts,
            refinement_successes=result.refinement_successes,
            conditioning_clean_starts=result.conditioning_clean_starts,
            starts_attempted=result.starts_attempted,
            valid=valid,
            params=None if params is None else np.asarray(params, dtype=float),
            feasible_value=feasible_value,
            feasible_unit_error=(
                float(diagnostics.max_unit_error)
                if diagnostics is not None
                else float("nan")
            ),
            feasible_adjacent_overlap=(
                float(diagnostics.max_adjacent_overlap)
                if diagnostics is not None
                else float("nan")
            ),
            feasible_kkt_stationarity=(
                float(diagnostics.kkt_stationarity)
                if diagnostics is not None
                else float("nan")
            ),
            feasible_jacobian_rank=(
                int(diagnostics.jacobian_rank) if diagnostics is not None else -1
            ),
            feasible_condition_number=(
                float(diagnostics.condition_number)
                if diagnostics is not None
                else float("nan")
            ),
            feasible_overshoot=(
                float(diagnostics.overshoot)
                if diagnostics is not None
                else float("nan")
            ),
            replication_spread=result.replication_spread,
            selected_initializer_raw_value=(
                selected_initializer.initializer_raw_value
                if selected_initializer is not None
                else float("nan")
            ),
            selected_initializer_penalized_value=(
                selected_initializer.initializer_penalized_value
                if selected_initializer is not None
                else float("nan")
            ),
            selected_initializer_adjacent_overlap=(
                selected_initializer.initializer_max_adjacent_overlap
                if selected_initializer is not None
                else float("nan")
            ),
            selected_initializer_start_index=(
                selected_initializer.start_index
                if selected_initializer is not None
                else -1
            ),
            selected_initializer_success=(
                selected_initializer.initializer_success
                if selected_initializer is not None
                else False
            ),
            best_refined_start_index=(
                result.best_refined_start_index
                if result.best_refined_start_index is not None
                else -1
            ),
            best_refined_solver_success=result.best_refined_solver_success,
            failure_code=FAILURE_CODES[result.failure_code],
        )

    from src.kcbs.optimize import kcbs_violation_result

    result = kcbs_violation_result(
        matrix,
        n_trials=settings.n_trials,
        x0=x0,
        profile=False,
        use_gradient=True,
        seed=int(seed),
        ftol=settings.optimizer_ftol,
    )

    raw = float(result.raw_value) if result.raw_value is not None else float("nan")
    penalized = float(result.value) if result.value is not None else float("nan")
    penalty = float(result.penalty) if result.penalty is not None else float("nan")
    overlap = (
        float(result.max_adjacent_overlap)
        if result.max_adjacent_overlap is not None
        else float("nan")
    )
    score = raw if settings.score_kind == "raw" else penalized
    valid = bool(result.status == "ok" and np.isfinite(score) and np.isfinite(overlap))
    if settings.max_adjacent_overlap is not None:
        valid = valid and overlap <= settings.max_adjacent_overlap

    beta = (
        normalized_violation(
            score,
            threshold_offset=settings.beta_threshold_offset,
            clip=settings.clip_beta,
        )
        if valid
        else float("nan")
    )
    unclipped_beta = (
        normalized_violation(
            score,
            threshold_offset=settings.beta_threshold_offset,
            clip=False,
        )
        if valid
        else float("nan")
    )
    params = (
        np.asarray(result.params, dtype=float).copy()
        if valid and result.params is not None
        else None
    )
    return KCBSObservation(
        score=float(score),
        beta=float(beta),
        unclipped_beta=float(unclipped_beta),
        beta_roundoff_clamped=bool(
            valid and settings.clip_beta and unclipped_beta > 1.0
        ),
        raw_value=raw,
        penalized_value=penalized,
        penalty=penalty,
        max_adjacent_overlap=overlap,
        initializer_max_adjacent_overlap=overlap,
        n_success=int(result.n_success),
        finite_endpoints=sum(
            endpoint is not None for endpoint in result.trial_terminal_params
        ),
        accepted_starts=int(result.n_success),
        refinement_successes=0,
        conditioning_clean_starts=0,
        starts_attempted=int(result.n_trials),
        valid=valid,
        params=params,
        feasible_value=float("nan"),
        feasible_unit_error=float("nan"),
        feasible_adjacent_overlap=float("nan"),
        feasible_kkt_stationarity=float("nan"),
        feasible_jacobian_rank=-1,
        feasible_condition_number=float("nan"),
        feasible_overshoot=float("nan"),
        replication_spread=float("nan"),
        selected_initializer_raw_value=raw,
        selected_initializer_penalized_value=penalized,
        selected_initializer_adjacent_overlap=overlap,
        selected_initializer_start_index=(
            int(result.best_trial) if result.best_trial is not None else -1
        ),
        selected_initializer_success=bool(result.status == "ok"),
        best_refined_start_index=-1,
        best_refined_solver_success=False,
        failure_code=FAILURE_CODES[
            "ok" if valid else "penalty_gate_rejected"
        ],
    )


def hybrid_trajectory(
    theta: float,
    phi: float,
    unitary_powers: np.ndarray,
    *,
    kcbs: KCBSSettings = KCBSSettings(),
    temporal: HybridSettings = HybridSettings(),
    seed: int = 0,
) -> dict[str, np.ndarray | float]:
    """Compute the hybrid score and diagnostics for one initial state."""

    powers = np.asarray(unitary_powers, dtype=complex)
    if powers.ndim != 3 or powers.shape[1:] != (3, 3):
        raise ValueError("unitary_powers must have shape (n_steps, 3, 3)")
    if powers.shape[0] < 2:
        raise ValueError("the hybrid score requires at least two time steps")

    initial_state = coherent_state_vector(theta, phi)
    n_steps = int(powers.shape[0])
    beta = np.full(n_steps, np.nan, dtype=float)
    unclipped_beta = np.full(n_steps, np.nan, dtype=float)
    beta_roundoff_clamped = np.zeros(n_steps, dtype=bool)
    scores = np.full(n_steps, np.nan, dtype=float)
    raw_values = np.full(n_steps, np.nan, dtype=float)
    penalized_values = np.full(n_steps, np.nan, dtype=float)
    penalties = np.full(n_steps, np.nan, dtype=float)
    initializer_overlaps = np.full(n_steps, np.nan, dtype=float)
    selected_overlaps = np.full(n_steps, np.nan, dtype=float)
    successes = np.zeros(n_steps, dtype=int)
    finite_endpoints = np.zeros(n_steps, dtype=int)
    accepted_starts = np.zeros(n_steps, dtype=int)
    refinement_successes = np.zeros(n_steps, dtype=int)
    conditioning_clean_starts = np.zeros(n_steps, dtype=int)
    starts_attempted = np.zeros(n_steps, dtype=int)
    failure_codes = np.zeros(n_steps, dtype=np.uint8)
    feasible_values = np.full(n_steps, np.nan, dtype=float)
    feasible_unit_errors = np.full(n_steps, np.nan, dtype=float)
    feasible_adjacent_overlaps = np.full(n_steps, np.nan, dtype=float)
    feasible_kkt_stationarity = np.full(n_steps, np.nan, dtype=float)
    feasible_jacobian_ranks = np.full(n_steps, -1, dtype=np.int8)
    feasible_condition_numbers = np.full(n_steps, np.nan, dtype=float)
    feasible_overshoots = np.full(n_steps, np.nan, dtype=float)
    replication_spreads = np.full(n_steps, np.nan, dtype=float)
    selected_initializer_raw_values = np.full(n_steps, np.nan, dtype=float)
    selected_initializer_penalized_values = np.full(
        n_steps, np.nan, dtype=float
    )
    selected_initializer_adjacent_overlaps = np.full(
        n_steps, np.nan, dtype=float
    )
    selected_initializer_start_indices = np.full(n_steps, -1, dtype=np.int16)
    selected_initializer_success = np.zeros(n_steps, dtype=bool)
    best_refined_start_indices = np.full(n_steps, -1, dtype=np.int16)
    best_refined_solver_success = np.zeros(n_steps, dtype=bool)
    initializer_gate_valid = np.zeros(n_steps, dtype=bool)
    valid = np.zeros(n_steps, dtype=bool)
    returns = np.empty(n_steps, dtype=float)

    warm_params: np.ndarray | None = None
    for time_index, evolution in enumerate(powers):
        state = evolution @ initial_state
        state = state / np.linalg.norm(state)
        returns[time_index] = float(abs(np.vdot(initial_state, state)) ** 2)
        rho = np.outer(state, state.conj())
        observation = evaluate_kcbs_state(
            rho,
            kcbs,
            seed=derive_seed(seed, time_index),
            x0=warm_params if kcbs.warm_start else None,
        )
        scores[time_index] = observation.score
        beta[time_index] = observation.beta
        unclipped_beta[time_index] = observation.unclipped_beta
        beta_roundoff_clamped[time_index] = observation.beta_roundoff_clamped
        raw_values[time_index] = observation.raw_value
        penalized_values[time_index] = observation.penalized_value
        penalties[time_index] = observation.penalty
        initializer_overlaps[time_index] = (
            observation.initializer_max_adjacent_overlap
        )
        selected_overlaps[time_index] = observation.max_adjacent_overlap
        successes[time_index] = observation.n_success
        finite_endpoints[time_index] = observation.finite_endpoints
        accepted_starts[time_index] = observation.accepted_starts
        refinement_successes[time_index] = observation.refinement_successes
        conditioning_clean_starts[time_index] = (
            observation.conditioning_clean_starts
        )
        starts_attempted[time_index] = observation.starts_attempted
        failure_codes[time_index] = observation.failure_code
        feasible_values[time_index] = observation.feasible_value
        feasible_unit_errors[time_index] = observation.feasible_unit_error
        feasible_adjacent_overlaps[time_index] = (
            observation.feasible_adjacent_overlap
        )
        feasible_kkt_stationarity[time_index] = (
            observation.feasible_kkt_stationarity
        )
        feasible_jacobian_ranks[time_index] = (
            observation.feasible_jacobian_rank
        )
        feasible_condition_numbers[time_index] = (
            observation.feasible_condition_number
        )
        feasible_overshoots[time_index] = observation.feasible_overshoot
        replication_spreads[time_index] = observation.replication_spread
        selected_initializer_raw_values[time_index] = (
            observation.selected_initializer_raw_value
        )
        selected_initializer_penalized_values[time_index] = (
            observation.selected_initializer_penalized_value
        )
        selected_initializer_adjacent_overlaps[time_index] = (
            observation.selected_initializer_adjacent_overlap
        )
        selected_initializer_start_indices[time_index] = (
            observation.selected_initializer_start_index
        )
        selected_initializer_success[time_index] = (
            observation.selected_initializer_success
        )
        best_refined_start_indices[time_index] = (
            observation.best_refined_start_index
        )
        best_refined_solver_success[time_index] = (
            observation.best_refined_solver_success
        )
        initializer_gate_valid[time_index] = bool(
            np.isfinite(observation.raw_value)
            and np.isfinite(observation.initializer_max_adjacent_overlap)
            and observation.initializer_max_adjacent_overlap
            <= kcbs.initializer_comparison_gate
        )
        valid[time_index] = observation.valid
        if kcbs.warm_start and observation.params is not None:
            warm_params = observation.params

    def finite_max(values: np.ndarray) -> float:
        return (
            float(np.nanmax(values))
            if np.any(np.isfinite(values))
            else float("nan")
        )

    metrics = hybrid_components(beta, returns, temporal)
    metrics.update({
        "optimizer_success_fraction": float(np.mean(valid)),
        "max_adjacent_overlap": finite_max(selected_overlaps),
        "mean_penalty": (
            float(np.nanmean(penalties))
            if np.any(np.isfinite(penalties))
            else float("nan")
        ),
    })
    if kcbs.constraint_policy == "feasible_slsqp":
        initializer_raw_beta = np.asarray(
            [
                normalized_violation(
                    value,
                    threshold_offset=kcbs.beta_threshold_offset,
                    clip=True,
                )
                for value in raw_values
            ]
        )
        initializer_penalized_beta = np.asarray(
            [
                normalized_violation(
                    value,
                    threshold_offset=kcbs.beta_threshold_offset,
                    clip=True,
                )
                for value in penalized_values
            ]
        )
        penalty_gate_raw_beta = initializer_raw_beta.copy()
        penalty_gate_raw_beta[~initializer_gate_valid] = np.nan
        selected_initializer_raw_beta = np.asarray(
            [
                normalized_violation(
                    value,
                    threshold_offset=kcbs.beta_threshold_offset,
                    clip=True,
                )
                for value in selected_initializer_raw_values
            ]
        )
        initializer_raw_metrics = hybrid_components(
            initializer_raw_beta, returns, temporal
        )
        initializer_penalized_metrics = hybrid_components(
            initializer_penalized_beta, returns, temporal
        )
        penalty_gate_metrics = hybrid_components(
            penalty_gate_raw_beta, returns, temporal
        )
        selected_initializer_metrics = hybrid_components(
            selected_initializer_raw_beta, returns, temporal
        )
        metrics.update({
            "hybrid_initializer_raw": initializer_raw_metrics["hybrid_mean"],
            "hybrid_initializer_penalized": (
                initializer_penalized_metrics["hybrid_mean"]
            ),
            "hybrid_penalty_gate_raw": penalty_gate_metrics["hybrid_mean"],
            "hybrid_selected_initializer_raw": (
                selected_initializer_metrics["hybrid_mean"]
            ),
            "initializer_gate_valid_fraction": float(
                np.mean(initializer_gate_valid)
            ),
            "maximum_feasible_unit_error": finite_max(feasible_unit_errors),
            "maximum_feasible_kkt_stationarity": finite_max(
                feasible_kkt_stationarity
            ),
            "maximum_feasible_overshoot": finite_max(feasible_overshoots),
            "maximum_replication_spread": finite_max(replication_spreads),
            "mean_starts_attempted": float(np.mean(starts_attempted)),
            "mean_accepted_starts": float(np.mean(accepted_starts)),
            "mean_refinement_successes": float(
                np.mean(refinement_successes)
            ),
            "mean_conditioning_clean_starts": float(
                np.mean(conditioning_clean_starts)
            ),
        })
    output = {
        **metrics,
        "beta": beta,
        "return_probabilities": returns,
        "raw_values": raw_values,
        "penalized_values": penalized_values,
        "penalties": penalties,
        "max_adjacent_overlaps": initializer_overlaps,
        "optimizer_successes": successes,
        "valid": valid,
    }
    if kcbs.constraint_policy == "feasible_slsqp":
        output.update({
            "unclipped_beta": unclipped_beta,
            "beta_roundoff_clamped": beta_roundoff_clamped,
            "scores": scores,
            "finite_endpoints": finite_endpoints,
            "accepted_starts": accepted_starts,
            "refinement_successes": refinement_successes,
            "conditioning_clean_starts": conditioning_clean_starts,
            "starts_attempted": starts_attempted,
            "failure_codes": failure_codes,
            "feasible_values": feasible_values,
            "feasible_unit_errors": feasible_unit_errors,
            "feasible_adjacent_overlaps": feasible_adjacent_overlaps,
            "feasible_kkt_stationarity": feasible_kkt_stationarity,
            "feasible_jacobian_ranks": feasible_jacobian_ranks,
            "feasible_condition_numbers": feasible_condition_numbers,
            "feasible_overshoots": feasible_overshoots,
            "replication_spreads": replication_spreads,
            "selected_initializer_raw_values": selected_initializer_raw_values,
            "selected_initializer_penalized_values": (
                selected_initializer_penalized_values
            ),
            "selected_initializer_adjacent_overlaps": (
                selected_initializer_adjacent_overlaps
            ),
            "selected_initializer_start_indices": (
                selected_initializer_start_indices
            ),
            "selected_initializer_success": selected_initializer_success,
            "best_refined_start_indices": best_refined_start_indices,
            "best_refined_solver_success": best_refined_solver_success,
            "initializer_gate_valid": initializer_gate_valid,
        })
    return output


def _hybrid_worker(
    task: tuple,
) -> tuple[int, int, dict[str, float], dict[str, np.ndarray] | None]:
    (
        i,
        j,
        theta,
        phi,
        powers,
        kcbs,
        temporal,
        seed,
        store_time_series,
    ) = task
    result = hybrid_trajectory(
        theta,
        phi,
        powers,
        kcbs=kcbs,
        temporal=temporal,
        seed=seed,
    )
    time_series_metrics = dict(TIME_SERIES_METRICS)
    if kcbs.constraint_policy == "feasible_slsqp":
        time_series_metrics.update(FEASIBLE_TIME_SERIES_METRICS)
    series = (
        {
            saved_name: np.asarray(result[result_name])
            for saved_name, result_name in time_series_metrics.items()
        }
        if store_time_series
        else None
    )
    return (
        int(i),
        int(j),
        {
            name: float(result[name])
            for name in (
                GRID_METRICS
                if kcbs.constraint_policy == "feasible_slsqp"
                else BASE_GRID_METRICS
            )
        },
        series,
    )


def _canonical_grid_sources(
    theta: np.ndarray,
    phi: np.ndarray,
    deduplicate_sphere: bool,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], list[tuple[int, int]]]]:
    """Map repeated seam and pole coordinates to one calculation."""

    sources: list[tuple[int, int]] = []
    targets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    periodic_phi = bool(
        phi.size > 1 and np.isclose(abs(phi[-1] - phi[0]), 2.0 * np.pi, atol=1e-12)
    )
    last_theta = theta.size - 1
    last_phi = phi.size - 1

    for i in range(theta.size):
        for j in range(phi.size):
            if not deduplicate_sphere:
                source = (i, j)
            elif i in {0, last_theta}:
                source = (i, 0)
            elif periodic_phi and j == last_phi:
                source = (i, 0)
            else:
                source = (i, j)
            if source not in targets:
                sources.append(source)
                targets[source] = []
            targets[source].append((i, j))
    return sources, targets


def hybrid_grid(
    unitary: np.ndarray,
    theta: Iterable[float],
    phi: Iterable[float],
    *,
    n_steps: int,
    kcbs: KCBSSettings = KCBSSettings(),
    temporal: HybridSettings = HybridSettings(),
    seed: int = 0,
    workers: int = 1,
    deduplicate_sphere: bool = True,
    store_time_series: bool = False,
    progress: bool = True,
) -> dict[str, np.ndarray]:
    """Compute a deterministic hybrid field on a spherical angle grid."""

    from src.utils.parallel import resolve_workers, run_parallel_unordered

    theta_values = np.asarray(tuple(theta), dtype=float)
    phi_values = np.asarray(tuple(phi), dtype=float)
    if theta_values.ndim != 1 or phi_values.ndim != 1:
        raise ValueError("theta and phi must be one-dimensional")
    if theta_values.size < 2 or phi_values.size < 2:
        raise ValueError("theta and phi must each contain at least two points")

    powers = cumulative_unitaries(unitary, n_steps)
    grid_metrics = (
        GRID_METRICS
        if kcbs.constraint_policy == "feasible_slsqp"
        else BASE_GRID_METRICS
    )
    grids = {
        name: np.full((theta_values.size, phi_values.size), np.nan, dtype=float)
        for name in grid_metrics
    }
    sources, targets = _canonical_grid_sources(
        theta_values, phi_values, deduplicate_sphere
    )
    tasks = [
        (
            i,
            j,
            float(theta_values[i]),
            float(phi_values[j]),
            powers,
            kcbs,
            temporal,
            derive_seed(seed, i, j),
            bool(store_time_series),
        )
        for i, j in sources
    ]

    series_shape = (theta_values.size, phi_values.size, n_steps)
    time_series = None
    if store_time_series:
        time_series_dtypes = dict(TIME_SERIES_DTYPES)
        if kcbs.constraint_policy == "feasible_slsqp":
            time_series_dtypes.update(FEASIBLE_TIME_SERIES_DTYPES)
        time_series = {
            name: np.full(
                series_shape,
                np.nan if np.issubdtype(dtype, np.floating) else 0,
                dtype=dtype,
            )
            for name, dtype in time_series_dtypes.items()
        }

    n_workers = resolve_workers(workers)
    if n_workers == 1:
        results = (_hybrid_worker(task) for task in tasks)
    else:
        results = run_parallel_unordered(
            _hybrid_worker,
            tasks,
            workers=n_workers,
            progress=progress,
            desc="hybrid field",
        )

    for i, j, values, series in results:
        for target_i, target_j in targets[(i, j)]:
            for name, value in values.items():
                grids[name][target_i, target_j] = value
            if time_series is not None and series is not None:
                for name, series_values in series.items():
                    time_series[name][target_i, target_j] = series_values

    canonical_source_mask = np.zeros(
        (theta_values.size, phi_values.size), dtype=bool
    )
    for i, j in sources:
        canonical_source_mask[i, j] = True
    output = {
        "theta": theta_values,
        "phi": phi_values,
        "canonical_source_mask": canonical_source_mask,
        **grids,
    }
    if time_series is not None:
        output.update(time_series)
    return output


def plot_hybrid_field(theta: np.ndarray, phi: np.ndarray, values: np.ndarray):
    """Plot the mean-based hybrid field on the spherical angle grid."""

    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(6.8, 4.9))
    image = axis.contourf(phi, theta, values, levels=30, cmap="magma")
    fig.colorbar(image, ax=axis).set_label(r"$K_{\mathrm{hybrid}}^{(\mu)}$")
    axis.set_xlabel(r"$\phi$")
    axis.set_ylabel(r"$\theta$")
    axis.set_xlim(-np.pi, np.pi)
    axis.set_ylim(0.0, np.pi)
    axis.set_xticks([-np.pi, -np.pi / 2, 0.0, np.pi / 2, np.pi])
    axis.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    axis.set_yticks([0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    axis.set_yticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    fig.tight_layout()
    return fig


def plot_policy_comparison(
    theta: np.ndarray,
    phi: np.ndarray,
    initializer: np.ndarray,
    feasible: np.ndarray,
    initializer_gate_valid_fraction: np.ndarray,
):
    """Plot matched penalty-initializer and feasible fields with their change."""

    import matplotlib.pyplot as plt

    initial_values = np.asarray(initializer, dtype=float)
    feasible_values = np.asarray(feasible, dtype=float)
    finite = np.concatenate(
        (
            initial_values[np.isfinite(initial_values)],
            feasible_values[np.isfinite(feasible_values)],
        )
    )
    if finite.size == 0:
        raise ValueError("policy comparison has no finite values")
    lower = float(np.min(finite))
    upper = float(np.max(finite))
    if np.isclose(lower, upper):
        upper = lower + 1e-12
    common_levels = np.linspace(lower, upper, 31)
    difference = feasible_values - initial_values
    finite_difference = np.abs(difference[np.isfinite(difference)])
    difference_limit = (
        float(np.max(finite_difference)) if finite_difference.size else 1e-12
    )
    difference_limit = max(difference_limit, 1e-12)

    fig, axes = plt.subplots(1, 4, figsize=(21.0, 4.7), sharex=True, sharey=True)
    for axis, values, title in (
        (axes[0], initial_values, "Penalty initializer (raw; gate not applied)"),
        (axes[1], feasible_values, "Feasible SLSQP (raw)"),
    ):
        image = axis.contourf(
            phi, theta, values, levels=common_levels, cmap="magma"
        )
        fig.colorbar(image, ax=axis)
        axis.set_title(title)
    change = axes[2].contourf(
        phi,
        theta,
        difference,
        levels=np.linspace(-difference_limit, difference_limit, 31),
        cmap="RdBu_r",
    )
    fig.colorbar(change, ax=axes[2])
    axes[2].set_title("Feasible minus initializer")
    gate = axes[3].contourf(
        phi,
        theta,
        initializer_gate_valid_fraction,
        levels=np.linspace(0.0, 1.0, 21),
        cmap="viridis",
    )
    fig.colorbar(gate, ax=axes[3])
    axes[3].set_title("Initializer gate-valid fraction")
    for axis in axes:
        axis.set_xlabel(r"$\phi$")
        axis.set_xlim(-np.pi, np.pi)
        axis.set_ylim(0.0, np.pi)
    axes[0].set_ylabel(r"$\theta$")
    fig.tight_layout()
    return fig


def run_hybrid(config: dict, seed: int, workers: int) -> tuple[dict, dict, dict, dict]:
    """Run one submitted Figure 2 hybrid-field calculation."""

    from src.systems.qkt.unitary import U_qkt

    params = config["parameters"]
    p = float(params["p"])
    kappa = float(params["kappa"])
    n_steps = int(params["n_steps"])
    resolution = int(params["resolution"])
    theta = np.linspace(0.0, np.pi, resolution)
    phi = np.linspace(-np.pi, np.pi, resolution)
    kcbs = KCBSSettings.from_mapping(params["kcbs"])
    temporal = HybridSettings.from_mapping(params["temporal"])

    arrays = hybrid_grid(
        U_qkt(p, kappa, 1),
        theta,
        phi,
        n_steps=n_steps,
        kcbs=kcbs,
        temporal=temporal,
        seed=seed,
        workers=workers,
        deduplicate_sphere=bool(params.get("deduplicate_sphere", True)),
        store_time_series=bool(params.get("store_time_series", True)),
    )
    arrays.update(
        {
            "p": p,
            "kappa": kappa,
            "n_steps": n_steps,
            "resolution": resolution,
        }
    )
    completion_failure = None
    if bool(config.get("require_complete_optimization", False)):
        required_grid_metrics = list(BASE_GRID_METRICS)
        if kcbs.constraint_policy == "feasible_slsqp":
            required_grid_metrics.remove("mean_penalty")
            required_grid_metrics.extend(
                name
                for name in FEASIBLE_GRID_METRICS
                if name
                not in {
                    "hybrid_initializer_raw",
                    "hybrid_initializer_penalized",
                    "hybrid_penalty_gate_raw",
                    "hybrid_selected_initializer_raw",
                }
            )
        try:
            require_complete_optimization(
                "hybrid field",
                arrays["optimizer_success_fraction"],
                {
                    name: arrays[name]
                    for name in required_grid_metrics
                    if name != "optimizer_success_fraction"
                },
            )
        except RuntimeError as exc:
            completion_failure = str(exc)

    summary = {
        "paper_quality_status": (
            "failed" if completion_failure is not None else "complete"
        ),
        "paper_quality_failure": completion_failure,
        "hybrid_mean": scalar_summary(arrays["hybrid_mean"]),
        "hybrid_std_historical": scalar_summary(arrays["hybrid_std"]),
        "minimum_optimizer_success_fraction": float(
            np.nanmin(arrays["optimizer_success_fraction"])
        ),
        "maximum_adjacent_overlap": float(np.nanmax(arrays["max_adjacent_overlap"])),
        "kcbs_settings": kcbs,
        "temporal_settings": temporal,
        "failure_codes": FAILURE_CODES,
    }
    if kcbs.constraint_policy == "feasible_slsqp" and "starts_attempted" in arrays:
        canonical = arrays["canonical_source_mask"]
        starts_total = float(np.sum(arrays["starts_attempted"][canonical]))
        finite_total = float(np.sum(arrays["finite_endpoints"][canonical]))
        summary["feasible_start_fractions_canonical_sources"] = {
            "state_time_points": int(arrays["starts_attempted"][canonical].size),
            "initializer_success": (
                float(np.sum(arrays["optimizer_successes"][canonical]))
                / starts_total
                if starts_total
                else None
            ),
            "finite_endpoint": (
                finite_total / starts_total if starts_total else None
            ),
            "refinement_success": (
                float(np.sum(arrays["refinement_successes"][canonical]))
                / finite_total
                if finite_total
                else None
            ),
            "numerically_accepted": (
                float(np.sum(arrays["accepted_starts"][canonical]))
                / starts_total
                if starts_total
                else None
            ),
            "conditioning_clean": (
                float(np.sum(arrays["conditioning_clean_starts"][canonical]))
                / starts_total
                if starts_total
                else None
            ),
        }
        initializer_gate_valid = arrays["initializer_gate_valid_mask"][canonical]
        feasible_valid = arrays["valid_mask"][canonical]
        rejected = ~initializer_gate_valid
        rescued = rejected & feasible_valid
        rejected_count = int(np.count_nonzero(rejected))
        initializer_complete = np.all(initializer_gate_valid, axis=1)
        feasible_complete = np.all(feasible_valid, axis=1)
        trajectory_count = int(initializer_complete.size)
        summary["candidate_policy_retention_canonical_sources"] = {
            "state_time_points": int(initializer_gate_valid.size),
            "initializer_gate_rejected_state_times": rejected_count,
            "feasible_valid_among_rejected": int(np.count_nonzero(rescued)),
            "rescue_fraction": (
                float(np.count_nonzero(rescued)) / rejected_count
                if rejected_count
                else None
            ),
            "trajectories": trajectory_count,
            "initializer_gate_complete_trajectories": int(
                np.count_nonzero(initializer_complete)
            ),
            "initializer_gate_complete_fraction": (
                float(np.mean(initializer_complete))
                if trajectory_count
                else None
            ),
            "feasible_complete_trajectories": int(
                np.count_nonzero(feasible_complete)
            ),
            "feasible_complete_fraction": (
                float(np.mean(feasible_complete)) if trajectory_count else None
            ),
        }
    figure_name = str(config.get("figure_name", "hybrid_field"))

    def record_plot_failure(label: str, exc: Exception) -> None:
        reason = f"{label}: {type(exc).__name__}: {exc}"
        previous = summary.get("paper_quality_failure")
        summary["paper_quality_status"] = "failed"
        summary["paper_quality_failure"] = (
            f"{previous}; {reason}" if previous else reason
        )

    figures = {}
    try:
        figures[figure_name] = plot_hybrid_field(
            theta, phi, arrays["hybrid_mean"]
        )
    except Exception as exc:
        summary["field_plot_error"] = f"{type(exc).__name__}: {exc}"
        record_plot_failure("field plot failed", exc)
    if kcbs.constraint_policy == "feasible_slsqp":
        difference = arrays["hybrid_mean"] - arrays["hybrid_initializer_raw"]
        summary["feasible_minus_ungated_initializer_raw"] = scalar_summary(
            difference
        )
        try:
            figures[f"{figure_name}_method_comparison"] = (
                plot_policy_comparison(
                    theta,
                    phi,
                    arrays["hybrid_initializer_raw"],
                    arrays["hybrid_mean"],
                    arrays["initializer_gate_valid_fraction"],
                )
            )
        except Exception as exc:
            summary["method_comparison_plot_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
            record_plot_failure("method-comparison plot failed", exc)
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    field_table = {
        "theta": theta_grid,
        "phi": phi_grid,
        "hybrid_mean": arrays["hybrid_mean"],
        "mean_beta": arrays["mean_beta"],
        "return_decay": arrays["return_decay"],
        "regularity": arrays["regularity"],
        "optimizer_valid_fraction": arrays["optimizer_success_fraction"],
        "max_adjacent_overlap": arrays["max_adjacent_overlap"],
    }
    if kcbs.constraint_policy == "feasible_slsqp":
        field_table.update({
            "hybrid_initializer_raw": arrays["hybrid_initializer_raw"],
            "hybrid_initializer_penalized": arrays[
                "hybrid_initializer_penalized"
            ],
            "hybrid_penalty_gate_raw": arrays["hybrid_penalty_gate_raw"],
            "hybrid_selected_initializer_raw": arrays[
                "hybrid_selected_initializer_raw"
            ],
            "initializer_gate_valid_fraction": arrays[
                "initializer_gate_valid_fraction"
            ],
            "feasible_minus_ungated_initializer_raw": (
                arrays["hybrid_mean"] - arrays["hybrid_initializer_raw"]
            ),
        })
    tables = {"field": field_table}
    return arrays, summary, figures, tables
