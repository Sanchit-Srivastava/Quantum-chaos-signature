"""Mean-based hybrid contextuality field used in the May 2026 submission."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
FEASIBLE_COMPARISON_GRID_METRICS = (
    "hybrid_initializer_raw",
    "hybrid_initializer_penalized",
    "hybrid_penalty_gate_raw",
    "initializer_gate_valid_fraction",
)
FEASIBLE_RESTART_GRID_METRICS = (
    "maximum_replication_spread",
    "mean_starts_attempted",
    "mean_initializer_successes",
    "mean_accepted_starts",
    "mean_refinement_successes",
)
FEASIBLE_GRID_METRICS = (
    FEASIBLE_COMPARISON_GRID_METRICS + FEASIBLE_RESTART_GRID_METRICS
)
BEST_FEASIBLE_GRID_METRICS = FEASIBLE_COMPARISON_GRID_METRICS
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
    "feasible_scores": "feasible_values",
    "feasible_adjacent_overlaps": "feasible_adjacent_overlaps",
    "replication_spreads": "replication_spreads",
    "starts_attempted": "starts_attempted",
    "accepted_starts": "accepted_starts",
    "refinement_successes": "refinement_successes",
    "initializer_gate_valid_mask": "initializer_gate_valid",
}
BEST_FEASIBLE_TIME_SERIES_METRICS = {
    name: source
    for name, source in FEASIBLE_TIME_SERIES_METRICS.items()
    if name
    in {
        "feasible_scores",
        "feasible_adjacent_overlaps",
        "initializer_gate_valid_mask",
    }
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
    "feasible_scores": np.float64,
    "feasible_adjacent_overlaps": np.float32,
    "replication_spreads": np.float32,
    "starts_attempted": np.int16,
    "accepted_starts": np.int16,
    "refinement_successes": np.int16,
    "initializer_gate_valid_mask": bool,
}
BEST_FEASIBLE_TIME_SERIES_DTYPES = {
    name: dtype
    for name, dtype in FEASIBLE_TIME_SERIES_DTYPES.items()
    if name in BEST_FEASIBLE_TIME_SERIES_METRICS
}


@dataclass
class KCBSObservation:
    """One optimized KCBS value and its numerical diagnostics."""

    score: float
    beta: float
    raw_value: float
    penalized_value: float
    penalty: float
    max_adjacent_overlap: float
    initializer_max_adjacent_overlap: float
    n_success: int
    accepted_starts: int
    refinement_successes: int
    starts_attempted: int
    valid: bool
    params: np.ndarray | None
    feasible_adjacent_overlap: float
    replication_spread: float
    best_minus_second_best_score_gap: float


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
            **settings.feasible_solver_options(),
        )
        diagnostics = (
            result.selected.diagnostics
            if result.valid and result.selected is not None
            else None
        )
        score = (
            float(diagnostics.score) if diagnostics is not None else float("nan")
        )
        valid = bool(diagnostics is not None and np.isfinite(score))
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
        feasible_overlap = (
            float(diagnostics.max_adjacent_overlap)
            if diagnostics is not None
            else float("nan")
        )
        return KCBSObservation(
            score=score,
            beta=float(beta),
            raw_value=result.initializer_raw_value,
            penalized_value=result.initializer_penalized_value,
            penalty=result.initializer_penalty,
            max_adjacent_overlap=feasible_overlap,
            initializer_max_adjacent_overlap=(
                result.initializer_max_adjacent_overlap
            ),
            n_success=result.initializer_successes,
            accepted_starts=result.accepted_starts,
            refinement_successes=result.refinement_successes,
            starts_attempted=result.starts_attempted,
            valid=valid,
            params=None if params is None else np.asarray(params, dtype=float),
            feasible_adjacent_overlap=feasible_overlap,
            replication_spread=result.replication_spread,
            best_minus_second_best_score_gap=(
                result.best_minus_second_best_score_gap
            ),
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
    params = (
        np.asarray(result.params, dtype=float).copy()
        if valid and result.params is not None
        else None
    )
    return KCBSObservation(
        score=float(score),
        beta=float(beta),
        raw_value=raw,
        penalized_value=penalized,
        penalty=penalty,
        max_adjacent_overlap=overlap,
        initializer_max_adjacent_overlap=overlap,
        n_success=int(result.n_success),
        accepted_starts=int(result.n_success),
        refinement_successes=0,
        starts_attempted=int(result.n_trials),
        valid=valid,
        params=params,
        feasible_adjacent_overlap=float("nan"),
        replication_spread=float("nan"),
        best_minus_second_best_score_gap=float("nan"),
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
    raw_values = np.full(n_steps, np.nan, dtype=float)
    penalized_values = np.full(n_steps, np.nan, dtype=float)
    penalties = np.full(n_steps, np.nan, dtype=float)
    initializer_overlaps = np.full(n_steps, np.nan, dtype=float)
    selected_overlaps = np.full(n_steps, np.nan, dtype=float)
    successes = np.zeros(n_steps, dtype=int)
    accepted_starts = np.zeros(n_steps, dtype=int)
    refinement_successes = np.zeros(n_steps, dtype=int)
    starts_attempted = np.zeros(n_steps, dtype=int)
    feasible_values = np.full(n_steps, np.nan, dtype=float)
    feasible_adjacent_overlaps = np.full(n_steps, np.nan, dtype=float)
    replication_spreads = np.full(n_steps, np.nan, dtype=float)
    best_minus_second_best_score_gaps = np.full(n_steps, np.nan, dtype=float)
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
        beta[time_index] = observation.beta
        raw_values[time_index] = observation.raw_value
        penalized_values[time_index] = observation.penalized_value
        penalties[time_index] = observation.penalty
        initializer_overlaps[time_index] = (
            observation.initializer_max_adjacent_overlap
        )
        selected_overlaps[time_index] = observation.max_adjacent_overlap
        successes[time_index] = observation.n_success
        accepted_starts[time_index] = observation.accepted_starts
        refinement_successes[time_index] = observation.refinement_successes
        starts_attempted[time_index] = observation.starts_attempted
        feasible_values[time_index] = (
            observation.score
            if kcbs.constraint_policy == "feasible_slsqp"
            else float("nan")
        )
        feasible_adjacent_overlaps[time_index] = (
            observation.feasible_adjacent_overlap
        )
        replication_spreads[time_index] = observation.replication_spread
        best_minus_second_best_score_gaps[time_index] = (
            observation.best_minus_second_best_score_gap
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
        initializer_raw_metrics = hybrid_components(
            initializer_raw_beta, returns, temporal
        )
        initializer_penalized_metrics = hybrid_components(
            initializer_penalized_beta, returns, temporal
        )
        penalty_gate_metrics = hybrid_components(
            penalty_gate_raw_beta, returns, temporal
        )
        metrics.update({
            "hybrid_initializer_raw": initializer_raw_metrics["hybrid_mean"],
            "hybrid_initializer_penalized": (
                initializer_penalized_metrics["hybrid_mean"]
            ),
            "hybrid_penalty_gate_raw": penalty_gate_metrics["hybrid_mean"],
            "initializer_gate_valid_fraction": float(
                np.mean(initializer_gate_valid)
            ),
        })
        if kcbs.selection_rule == "replicated_best":
            metrics.update({
                "maximum_replication_spread": finite_max(replication_spreads),
                "mean_starts_attempted": float(np.mean(starts_attempted)),
                "mean_initializer_successes": float(np.mean(successes)),
                "mean_accepted_starts": float(np.mean(accepted_starts)),
                "mean_refinement_successes": float(
                    np.mean(refinement_successes)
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
            "accepted_starts": accepted_starts,
            "refinement_successes": refinement_successes,
            "starts_attempted": starts_attempted,
            "feasible_values": feasible_values,
            "feasible_adjacent_overlaps": feasible_adjacent_overlaps,
            "initializer_gate_valid": initializer_gate_valid,
        })
        if kcbs.selection_rule == "replicated_best":
            output["replication_spreads"] = replication_spreads
        else:
            output["best_minus_second_best_score_gaps"] = (
                best_minus_second_best_score_gaps
            )
    return output


def _hybrid_worker(
    task: tuple,
) -> tuple[
    int,
    int,
    dict[str, float],
    dict[str, np.ndarray] | None,
    dict[str, np.ndarray | int] | None,
]:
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
    if kcbs.selection_rule == "best_feasible_fixed5":
        time_series_metrics.pop("optimizer_successes")
    if kcbs.constraint_policy == "feasible_slsqp":
        time_series_metrics.update(
            BEST_FEASIBLE_TIME_SERIES_METRICS
            if kcbs.selection_rule == "best_feasible_fixed5"
            else FEASIBLE_TIME_SERIES_METRICS
        )
    series = (
        {
            saved_name: np.asarray(result[result_name])
            for saved_name, result_name in time_series_metrics.items()
        }
        if store_time_series
        else None
    )
    restart_diagnostics = None
    if kcbs.selection_rule == "best_feasible_fixed5":
        score_gaps = np.asarray(
            result["best_minus_second_best_score_gaps"], dtype=float
        )
        accepted_starts = np.asarray(result["accepted_starts"], dtype=int)
        restart_diagnostics = {
            "finite_score_gaps": score_gaps[np.isfinite(score_gaps)],
            "fewer_than_two_accepted_starts": int(
                np.count_nonzero(accepted_starts < 2)
            ),
            "no_accepted_start": int(np.count_nonzero(accepted_starts == 0)),
        }
    return (
        int(i),
        int(j),
        {
            name: float(result[name])
            for name in (
                BASE_GRID_METRICS
                + (
                    BEST_FEASIBLE_GRID_METRICS
                    if kcbs.selection_rule == "best_feasible_fixed5"
                    else FEASIBLE_GRID_METRICS
                )
                if kcbs.constraint_policy == "feasible_slsqp"
                else BASE_GRID_METRICS
            )
        },
        series,
        restart_diagnostics,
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
) -> dict[str, np.ndarray | float | int]:
    """Compute a deterministic hybrid field on a spherical angle grid."""

    from src.utils.parallel import resolve_workers, run_parallel_unordered

    theta_values = np.asarray(tuple(theta), dtype=float)
    phi_values = np.asarray(tuple(phi), dtype=float)
    if theta_values.ndim != 1 or phi_values.ndim != 1:
        raise ValueError("theta and phi must be one-dimensional")
    if theta_values.size < 2 or phi_values.size < 2:
        raise ValueError("theta and phi must each contain at least two points")

    powers = cumulative_unitaries(unitary, n_steps)
    grid_metrics = BASE_GRID_METRICS
    if kcbs.constraint_policy == "feasible_slsqp":
        grid_metrics += (
            BEST_FEASIBLE_GRID_METRICS
            if kcbs.selection_rule == "best_feasible_fixed5"
            else FEASIBLE_GRID_METRICS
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
        if kcbs.selection_rule == "best_feasible_fixed5":
            time_series_dtypes.pop("optimizer_successes")
        if kcbs.constraint_policy == "feasible_slsqp":
            time_series_dtypes.update(
                BEST_FEASIBLE_TIME_SERIES_DTYPES
                if kcbs.selection_rule == "best_feasible_fixed5"
                else FEASIBLE_TIME_SERIES_DTYPES
            )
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

    restart_gap_chunks: list[np.ndarray] = []
    fewer_than_two_accepted_starts = 0
    no_accepted_start = 0
    for i, j, values, series, restart_diagnostics in results:
        for target_i, target_j in targets[(i, j)]:
            for name, value in values.items():
                grids[name][target_i, target_j] = value
            if time_series is not None and series is not None:
                for name, series_values in series.items():
                    time_series[name][target_i, target_j] = series_values
        if restart_diagnostics is not None:
            finite_score_gaps = np.asarray(
                restart_diagnostics["finite_score_gaps"], dtype=float
            )
            if finite_score_gaps.size:
                restart_gap_chunks.append(finite_score_gaps)
            fewer_than_two_accepted_starts += int(
                restart_diagnostics["fewer_than_two_accepted_starts"]
            )
            no_accepted_start += int(restart_diagnostics["no_accepted_start"])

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
    if kcbs.selection_rule == "best_feasible_fixed5":
        output["trajectory_valid_mask"] = np.isclose(
            grids["optimizer_success_fraction"], 1.0, rtol=0.0, atol=1e-12
        )
        finite_gaps = (
            np.concatenate(restart_gap_chunks)
            if restart_gap_chunks
            else np.empty(0, dtype=float)
        )
        output.update({
            "best_minus_second_best_score_gap_median": (
                float(np.median(finite_gaps)) if finite_gaps.size else np.nan
            ),
            "best_minus_second_best_score_gap_95th_percentile": (
                float(np.percentile(finite_gaps, 95.0))
                if finite_gaps.size
                else np.nan
            ),
            "best_minus_second_best_score_gap_maximum": (
                float(np.max(finite_gaps)) if finite_gaps.size else np.nan
            ),
            "state_time_points_with_fewer_than_two_accepted_starts": (
                fewer_than_two_accepted_starts
            ),
            "state_time_points_with_no_accepted_start": no_accepted_start,
        })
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
    penalty_gate: np.ndarray,
    feasible: np.ndarray,
    penalty_gate_valid_fraction: np.ndarray,
):
    """Plot matched penalty-gate and feasible fields with their change."""

    import matplotlib.pyplot as plt

    penalty_values = np.asarray(penalty_gate, dtype=float)
    feasible_values = np.asarray(feasible, dtype=float)
    finite = np.concatenate(
        (
            penalty_values[np.isfinite(penalty_values)],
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
    difference = feasible_values - penalty_values
    finite_difference = np.abs(difference[np.isfinite(difference)])
    difference_limit = (
        float(np.max(finite_difference)) if finite_difference.size else 1e-12
    )
    difference_limit = max(difference_limit, 1e-12)

    fig, axes = plt.subplots(1, 4, figsize=(21.0, 4.7), sharex=True, sharey=True)
    for axis, values, title in (
        (axes[0], penalty_values, "Penalty gate (raw)"),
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
    axes[2].set_title("Feasible minus penalty gate")
    gate = axes[3].contourf(
        phi,
        theta,
        penalty_gate_valid_fraction,
        levels=np.linspace(0.0, 1.0, 21),
        cmap="viridis",
    )
    fig.colorbar(gate, ax=axes[3])
    axes[3].set_title("Penalty-gate valid fraction")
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
                for name in (
                    BEST_FEASIBLE_GRID_METRICS
                    if kcbs.selection_rule == "best_feasible_fixed5"
                    else FEASIBLE_GRID_METRICS
                )
                if name
                not in {
                    "hybrid_initializer_raw",
                    "hybrid_initializer_penalized",
                    "hybrid_penalty_gate_raw",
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

    kcbs_summary = asdict(kcbs)
    if kcbs.selection_rule == "best_feasible_fixed5":
        for obsolete_setting in (
            "retry_block_size",
            "replication_tolerance",
            "minimum_replicates",
        ):
            kcbs_summary.pop(obsolete_setting)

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
        "maximum_adjacent_amplitude": float(
            np.nanmax(arrays["max_adjacent_overlap"])
        ),
        "maximum_adjacent_projector_overlap": float(
            np.nanmax(arrays["max_adjacent_overlap"]) ** 2
        ),
        "kcbs_settings": kcbs_summary,
        "temporal_settings": temporal,
    }
    if kcbs.constraint_policy == "feasible_slsqp" and "valid_mask" in arrays:
        canonical = arrays["canonical_source_mask"]
        if kcbs.selection_rule == "replicated_best":
            convergence_summary = {
                "state_time_points": int(
                    arrays["starts_attempted"][canonical].size
                ),
                "starts_attempted": int(
                    np.sum(arrays["starts_attempted"][canonical])
                ),
                "initializer_converged": int(
                    np.sum(arrays["optimizer_successes"][canonical])
                ),
                "refinement_converged": int(
                    np.sum(arrays["refinement_successes"][canonical])
                ),
                "accepted_feasible_starts": int(
                    np.sum(arrays["accepted_starts"][canonical])
                ),
                "maximum_replication_spread": float(
                    np.nanmax(arrays["replication_spreads"][canonical])
                ),
            }
        else:
            convergence_summary = {
                "state_time_points": int(arrays["valid_mask"][canonical].size),
                "best_minus_second_best_accepted_score_gap": {
                    "median": float(
                        arrays["best_minus_second_best_score_gap_median"]
                    ),
                    "95th_percentile": float(
                        arrays[
                            "best_minus_second_best_score_gap_95th_percentile"
                        ]
                    ),
                    "maximum": float(
                        arrays["best_minus_second_best_score_gap_maximum"]
                    ),
                },
                "state_time_points_with_fewer_than_two_accepted_starts": int(
                    arrays[
                        "state_time_points_with_fewer_than_two_accepted_starts"
                    ]
                ),
            }
        summary["candidate_convergence_canonical_sources"] = convergence_summary
        initializer_gate_valid = arrays["initializer_gate_valid_mask"][canonical]
        feasible_valid = arrays["valid_mask"][canonical]
        valid_trajectories = np.all(feasible_valid, axis=-1)
        summary["candidate_validity_canonical_sources"] = {
            "state_time_points": int(initializer_gate_valid.size),
            "penalty_gate_valid_fraction": float(np.mean(initializer_gate_valid)),
            "feasible_valid_fraction": float(np.mean(feasible_valid)),
            "feasible_valid_state_time_points": int(np.count_nonzero(feasible_valid)),
            "feasible_invalid_state_time_points": int(
                np.count_nonzero(~feasible_valid)
            ),
            "state_time_points_with_no_accepted_start": int(
                arrays["state_time_points_with_no_accepted_start"]
                if kcbs.selection_rule == "best_feasible_fixed5"
                else np.count_nonzero(arrays["accepted_starts"][canonical] == 0)
            ),
            "trajectories": int(valid_trajectories.size),
            "valid_trajectories": int(np.count_nonzero(valid_trajectories)),
            "masked_trajectories": int(np.count_nonzero(~valid_trajectories)),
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
        difference = arrays["hybrid_mean"] - arrays["hybrid_penalty_gate_raw"]
        summary["feasible_minus_penalty_gate_raw"] = scalar_summary(
            difference
        )
        try:
            figures[f"{figure_name}_method_comparison"] = (
                plot_policy_comparison(
                    theta,
                    phi,
                    arrays["hybrid_penalty_gate_raw"],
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
            "initializer_gate_valid_fraction": arrays[
                "initializer_gate_valid_fraction"
            ],
            "feasible_minus_penalty_gate_raw": (
                arrays["hybrid_mean"] - arrays["hybrid_penalty_gate_raw"]
            ),
        })
        if kcbs.selection_rule == "best_feasible_fixed5":
            field_table["feasible_trajectory_valid"] = arrays[
                "trajectory_valid_mask"
            ]
    tables = {"field": field_table}
    return arrays, summary, figures, tables
