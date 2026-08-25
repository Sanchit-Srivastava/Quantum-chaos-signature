"""Global soft KCBS occupancy used for submitted Figure 1."""

from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import numpy as np

from .hybrid import coherent_state_vector, evaluate_kcbs_state
from .metrics import (
    KCBSSettings,
    derive_seed,
    require_complete_optimization,
    scalar_summary,
)


def sample_coherent_directions(
    n_samples: int,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw rotation-invariant spin-coherent directions on the sphere."""

    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    rng = np.random.default_rng(int(seed))
    cos_theta = rng.uniform(-1.0, 1.0, size=n_samples)
    phi = rng.uniform(-np.pi, np.pi, size=n_samples)
    return np.arccos(cos_theta), phi


def soft_weight(score: float, *, threshold_offset: float, width: float) -> float:
    """Stable logistic occupancy centered at ``2 + threshold_offset``."""

    if width <= 0:
        raise ValueError("width must be positive")
    if threshold_offset < 0:
        raise ValueError("threshold_offset cannot be negative")
    if not np.isfinite(score):
        return float("nan")
    scaled = (float(score) - (2.0 + float(threshold_offset))) / float(width)
    if scaled >= 0:
        return float(1.0 / (1.0 + np.exp(-scaled)))
    exp_scaled = np.exp(scaled)
    return float(exp_scaled / (1.0 + exp_scaled))


def soft_occupancy_single_kappa(
    unitary: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    *,
    n_steps: int,
    kcbs: KCBSSettings,
    threshold_offset: float = 0.01,
    width: float = 0.05,
    seed: int = 0,
) -> dict[str, np.ndarray | float | int]:
    """Average soft occupancy over coherent initial states and times."""

    matrix = np.asarray(unitary, dtype=complex)
    theta_values = np.asarray(theta, dtype=float)
    phi_values = np.asarray(phi, dtype=float)
    if matrix.shape != (3, 3):
        raise ValueError("unitary must have shape (3, 3)")
    if theta_values.shape != phi_values.shape or theta_values.ndim != 1:
        raise ValueError("theta and phi must be one-dimensional arrays of equal length")
    if theta_values.size < 1 or n_steps < 1:
        raise ValueError("at least one sample and one time step are required")

    state_means = np.full(theta_values.size, np.nan, dtype=float)
    state_valid_fractions = np.zeros(theta_values.size, dtype=float)
    state_max_overlaps = np.full(theta_values.size, np.nan, dtype=float)
    state_mean_penalties = np.full(theta_values.size, np.nan, dtype=float)
    raw_scores = np.full((theta_values.size, n_steps), np.nan, dtype=np.float32)
    penalized_scores = np.full_like(raw_scores, np.nan)
    orthogonality_penalties = np.full_like(raw_scores, np.nan)
    adjacent_overlaps = np.full_like(raw_scores, np.nan)
    optimizer_successes = np.zeros((theta_values.size, n_steps), dtype=np.int16)
    valid_mask = np.zeros((theta_values.size, n_steps), dtype=bool)
    feasible_reporting = kcbs.constraint_policy == "feasible_slsqp"
    reportable_scores = (
        np.full((theta_values.size, n_steps), np.nan, dtype=np.float64)
        if feasible_reporting
        else None
    )

    for sample_index, (theta_value, phi_value) in enumerate(
        zip(theta_values, phi_values, strict=True)
    ):
        state = coherent_state_vector(float(theta_value), float(phi_value))
        weights = np.full(n_steps, np.nan, dtype=float)
        overlaps = np.full(n_steps, np.nan, dtype=float)
        penalties = np.full(n_steps, np.nan, dtype=float)
        valid = np.zeros(n_steps, dtype=bool)
        warm_params: np.ndarray | None = None

        for time_index in range(n_steps):
            state = matrix @ state
            state = state / np.linalg.norm(state)
            rho = np.outer(state, state.conj())
            observation = evaluate_kcbs_state(
                rho,
                kcbs,
                seed=derive_seed(seed, sample_index, time_index),
                x0=warm_params if kcbs.warm_start else None,
            )
            valid[time_index] = observation.valid
            raw_scores[sample_index, time_index] = observation.raw_value
            penalized_scores[sample_index, time_index] = observation.penalized_value
            if reportable_scores is not None:
                reportable_scores[sample_index, time_index] = observation.score
            overlaps[time_index] = observation.max_adjacent_overlap
            penalties[time_index] = observation.penalty
            optimizer_successes[sample_index, time_index] = observation.n_success
            if observation.valid:
                weights[time_index] = soft_weight(
                    observation.score,
                    threshold_offset=threshold_offset,
                    width=width,
                )
                if kcbs.warm_start and observation.params is not None:
                    warm_params = observation.params

        adjacent_overlaps[sample_index] = overlaps
        orthogonality_penalties[sample_index] = penalties
        valid_mask[sample_index] = valid
        state_valid_fractions[sample_index] = float(np.mean(valid))
        include_state = (
            bool(
                np.all(
                    valid
                    & np.isfinite(reportable_scores[sample_index])
                )
            )
            if reportable_scores is not None
            else bool(np.any(valid))
        )
        if include_state:
            state_means[sample_index] = float(
                np.mean(weights)
                if feasible_reporting
                else np.nanmean(weights)
            )
        if np.any(valid):
            state_max_overlaps[sample_index] = float(np.nanmax(overlaps))
            state_mean_penalties[sample_index] = float(np.nanmean(penalties))

    finite_states = np.isfinite(state_means)
    if not np.any(finite_states):
        mean = stderr = float("nan")
    else:
        values = state_means[finite_states]
        mean = float(np.mean(values))
        stderr = (
            float(np.std(values, ddof=1) / np.sqrt(values.size))
            if values.size > 1
            else float("nan")
        )

    output: dict[str, np.ndarray | float | int] = {
        "mean": mean,
        "stderr": stderr,
        "state_means": state_means,
        "state_valid_fractions": state_valid_fractions,
        "state_max_overlaps": state_max_overlaps,
        "state_mean_penalties": state_mean_penalties,
        "optimizer_valid_fraction": float(np.mean(state_valid_fractions)),
        "raw_scores": raw_scores,
        "penalized_scores": penalized_scores,
        "orthogonality_penalties": orthogonality_penalties,
        "adjacent_overlaps": adjacent_overlaps,
        "optimizer_successes": optimizer_successes,
        "valid_mask": valid_mask,
    }
    if reportable_scores is not None:
        trajectory_valid_mask = np.all(
            valid_mask & np.isfinite(reportable_scores), axis=-1
        )
        output.update(
            {
                "reportable_scores": reportable_scores,
                "trajectory_valid_mask": trajectory_valid_mask,
                "valid_trajectory_count": int(
                    np.count_nonzero(trajectory_valid_mask)
                ),
                "masked_trajectory_count": int(
                    np.count_nonzero(~trajectory_valid_mask)
                ),
            }
        )
    return output


def _sweep_worker(
    task: tuple,
) -> tuple[int, dict[str, np.ndarray | float | int]]:
    (
        index,
        p,
        kappa,
        theta,
        phi,
        n_steps,
        kcbs,
        threshold_offset,
        width,
        seed,
    ) = task
    from src.systems.qkt.unitary import U_qkt

    result = soft_occupancy_single_kappa(
        U_qkt(float(p), float(kappa), 1),
        theta,
        phi,
        n_steps=int(n_steps),
        kcbs=kcbs,
        threshold_offset=float(threshold_offset),
        width=float(width),
        seed=int(seed),
    )
    return int(index), result


def soft_occupancy_sweep(
    p: float,
    kappas: Iterable[float],
    *,
    n_steps: int,
    n_samples: int,
    kcbs: KCBSSettings,
    threshold_offset: float = 0.01,
    width: float = 0.05,
    seed: int = 0,
    workers: int = 1,
    common_samples: bool = True,
    progress: bool = True,
) -> dict[str, np.ndarray]:
    """Compute the global score on a kappa grid with explicit RNG streams."""

    from src.utils.parallel import resolve_workers, run_parallel_unordered

    kappa_values = np.asarray(tuple(kappas), dtype=float)
    if kappa_values.ndim != 1 or kappa_values.size < 1:
        raise ValueError("kappas must be a non-empty one-dimensional sequence")

    common_theta: np.ndarray | None = None
    common_phi: np.ndarray | None = None
    if common_samples:
        common_theta, common_phi = sample_coherent_directions(
            n_samples, seed=derive_seed(seed, 0)
        )

    tasks = []
    sample_seeds = np.empty(kappa_values.size, dtype=np.uint32)
    optimizer_seeds = np.empty(kappa_values.size, dtype=np.uint32)
    sample_theta = np.empty((kappa_values.size, n_samples), dtype=float)
    sample_phi = np.empty_like(sample_theta)
    for index, kappa in enumerate(kappa_values):
        sample_seed = derive_seed(seed, 0 if common_samples else index)
        optimizer_seed = derive_seed(seed, 1, index)
        sample_seeds[index] = sample_seed
        optimizer_seeds[index] = optimizer_seed
        if common_samples:
            theta_values = common_theta
            phi_values = common_phi
        else:
            theta_values, phi_values = sample_coherent_directions(
                n_samples, seed=sample_seed
            )
        sample_theta[index] = theta_values
        sample_phi[index] = phi_values
        tasks.append(
            (
                index,
                float(p),
                float(kappa),
                theta_values,
                phi_values,
                int(n_steps),
                kcbs,
                float(threshold_offset),
                float(width),
                optimizer_seed,
            )
        )

    means = np.full(kappa_values.size, np.nan, dtype=float)
    stderrs = np.full(kappa_values.size, np.nan, dtype=float)
    valid_fractions = np.zeros(kappa_values.size, dtype=float)
    state_means = np.full((kappa_values.size, n_samples), np.nan, dtype=float)
    state_valid = np.zeros((kappa_values.size, n_samples), dtype=float)
    state_max_overlaps = np.full((kappa_values.size, n_samples), np.nan, dtype=float)
    state_mean_penalties = np.full((kappa_values.size, n_samples), np.nan, dtype=float)
    time_shape = (kappa_values.size, n_samples, n_steps)
    raw_scores = np.full(time_shape, np.nan, dtype=np.float32)
    penalized_scores = np.full(time_shape, np.nan, dtype=np.float32)
    orthogonality_penalties = np.full(time_shape, np.nan, dtype=np.float32)
    adjacent_overlaps = np.full(time_shape, np.nan, dtype=np.float32)
    optimizer_successes = np.zeros(time_shape, dtype=np.int16)
    valid_mask = np.zeros(time_shape, dtype=bool)
    feasible_reporting = kcbs.constraint_policy == "feasible_slsqp"
    reportable_scores = (
        np.full(time_shape, np.nan, dtype=np.float64)
        if feasible_reporting
        else None
    )
    trajectory_valid_mask = (
        np.zeros((kappa_values.size, n_samples), dtype=bool)
        if feasible_reporting
        else None
    )

    n_workers = resolve_workers(workers)
    if n_workers == 1:
        results = (_sweep_worker(task) for task in tasks)
    else:
        results = run_parallel_unordered(
            _sweep_worker,
            tasks,
            workers=min(n_workers, len(tasks)),
            progress=progress,
            desc="global KCBS sweep",
        )

    for index, result in results:
        means[index] = float(result["mean"])
        stderrs[index] = float(result["stderr"])
        valid_fractions[index] = float(result["optimizer_valid_fraction"])
        state_means[index] = np.asarray(result["state_means"], dtype=float)
        state_valid[index] = np.asarray(result["state_valid_fractions"], dtype=float)
        state_max_overlaps[index] = np.asarray(
            result["state_max_overlaps"], dtype=float
        )
        state_mean_penalties[index] = np.asarray(
            result["state_mean_penalties"], dtype=float
        )
        raw_scores[index] = result["raw_scores"]
        penalized_scores[index] = result["penalized_scores"]
        orthogonality_penalties[index] = result["orthogonality_penalties"]
        adjacent_overlaps[index] = result["adjacent_overlaps"]
        optimizer_successes[index] = result["optimizer_successes"]
        valid_mask[index] = result["valid_mask"]
        if reportable_scores is not None and trajectory_valid_mask is not None:
            reportable_scores[index] = result["reportable_scores"]
            trajectory_valid_mask[index] = result["trajectory_valid_mask"]

    output = {
        "kappas": kappa_values,
        "soft_occupancy": means,
        "stderr": stderrs,
        "optimizer_valid_fraction": valid_fractions,
        "state_means": state_means,
        "state_valid_fractions": state_valid,
        "state_max_overlaps": state_max_overlaps,
        "state_mean_penalties": state_mean_penalties,
        "sample_seeds": sample_seeds,
        "optimizer_seeds": optimizer_seeds,
        "sample_theta": sample_theta,
        "sample_phi": sample_phi,
        "raw_scores": raw_scores,
        "penalized_scores": penalized_scores,
        "orthogonality_penalties": orthogonality_penalties,
        "adjacent_overlaps": adjacent_overlaps,
        "optimizer_successes": optimizer_successes,
        "valid_mask": valid_mask,
    }
    if reportable_scores is not None and trajectory_valid_mask is not None:
        valid_trajectory_counts = np.count_nonzero(
            trajectory_valid_mask, axis=-1
        ).astype(np.int32)
        output.update(
            {
                "reportable_scores": reportable_scores,
                "trajectory_valid_mask": trajectory_valid_mask,
                "valid_trajectory_counts": valid_trajectory_counts,
                "masked_trajectory_counts": (
                    n_samples - valid_trajectory_counts
                ).astype(np.int32),
                "trajectory_valid_fractions": (
                    valid_trajectory_counts.astype(float) / n_samples
                ),
            }
        )
    return output


def plot_soft_occupancy(
    kappas: np.ndarray,
    values: np.ndarray,
    stderr: np.ndarray | None = None,
):
    """Plot the global sweep in the style used for submitted Figure 1."""

    import matplotlib.pyplot as plt

    kappa_values = np.asarray(kappas, dtype=float)
    occupancy = np.asarray(values, dtype=float)
    if (
        kappa_values.ndim != 1
        or kappa_values.size < 1
        or occupancy.shape != kappa_values.shape
    ):
        raise ValueError(
            "kappas and values must be nonempty one-dimensional arrays of equal length"
        )
    errors = None if stderr is None else np.asarray(stderr, dtype=float)
    if errors is not None and errors.shape != occupancy.shape:
        raise ValueError("stderr must have the same shape as values")
    if errors is not None and not np.any(np.isfinite(errors)):
        errors = None

    fig, axis = plt.subplots(figsize=(8.0, 6.0))
    axis.errorbar(
        kappa_values,
        occupancy,
        yerr=errors,
        fmt="o-",
        color="#2166ac",
        markersize=3.5,
        capsize=2.5,
        linewidth=1.4,
        elinewidth=1.0,
    )
    axis.axvline(2.1, color="red", linestyle=":", linewidth=1.2)
    axis.axvline(np.pi, color="red", linestyle=":", linewidth=1.2)
    axis.set_xlabel(r"$\kappa$")
    axis.set_ylabel("KCBS violations")
    axis.set_xlim(float(kappa_values[0]), float(kappa_values[-1]))
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def run_global(config: dict, seed: int, workers: int) -> tuple[dict, dict, dict, dict]:
    """Run the Figure 1 calculation described by one YAML file."""

    params = config["parameters"]
    p = float(params["p"])
    kappas = np.linspace(
        float(params["kappa_min"]),
        float(params["kappa_max"]),
        int(params["n_kappa"]),
    )
    n_steps = int(params["n_steps"])
    n_samples = int(params["n_samples"])
    threshold = float(params["soft_threshold_offset"])
    width = float(params["soft_width"])
    common_samples = bool(params.get("common_samples", True))
    kcbs = KCBSSettings.from_mapping(params["kcbs"])
    if (
        kcbs.constraint_policy == "feasible_slsqp"
        and kcbs.selection_rule != "best_feasible_fixed5"
    ):
        raise ValueError(
            "global feasible_slsqp runs require selection_rule: "
            "best_feasible_fixed5"
        )

    arrays = soft_occupancy_sweep(
        p,
        kappas,
        n_steps=n_steps,
        n_samples=n_samples,
        kcbs=kcbs,
        threshold_offset=threshold,
        width=width,
        seed=seed,
        workers=workers,
        common_samples=common_samples,
    )
    arrays.update(
        {
            "p": p,
            "n_steps": n_steps,
            "n_samples": n_samples,
            "soft_threshold_offset": threshold,
            "soft_width": width,
        }
    )
    completion_failure = None
    if bool(config.get("require_complete_optimization", False)):
        try:
            require_complete_optimization(
                "global sweep",
                arrays["optimizer_valid_fraction"],
                {
                    "soft_occupancy": arrays["soft_occupancy"],
                    "stderr": arrays["stderr"],
                },
            )
        except RuntimeError as exc:
            completion_failure = str(exc)

    kcbs_summary: KCBSSettings | dict[str, object] = kcbs
    if kcbs.selection_rule == "best_feasible_fixed5":
        kcbs_summary = asdict(kcbs)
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
        "soft_occupancy": scalar_summary(arrays["soft_occupancy"]),
        "minimum_optimizer_valid_fraction": float(
            np.min(arrays["optimizer_valid_fraction"])
        ),
        "kcbs_settings": kcbs_summary,
    }
    if kcbs.constraint_policy == "feasible_slsqp":
        valid_counts = arrays["valid_trajectory_counts"]
        masked_counts = arrays["masked_trajectory_counts"]
        summary.update(
            {
                "saved_score_arrays": {
                    "reportable": "reportable_scores",
                    "initializer_raw": "raw_scores",
                    "initializer_penalized": "penalized_scores",
                    "state_time_validity": "valid_mask",
                    "trajectory_validity": "trajectory_valid_mask",
                },
                "trajectory_validity": {
                    "total_trajectories": int(kappas.size * n_samples),
                    "valid_trajectories": int(np.sum(valid_counts)),
                    "masked_trajectories": int(np.sum(masked_counts)),
                    "minimum_valid_trajectories_per_kappa": int(
                        np.min(valid_counts)
                    ),
                    "maximum_masked_trajectories_per_kappa": int(
                        np.max(masked_counts)
                    ),
                },
            }
        )
    figures = {}
    try:
        figures[str(config.get("figure_name", "figure_1"))] = (
            plot_soft_occupancy(
                kappas, arrays["soft_occupancy"], arrays["stderr"]
            )
        )
    except Exception as exc:
        reason = f"figure plot failed: {type(exc).__name__}: {exc}"
        previous = summary.get("paper_quality_failure")
        summary["paper_quality_status"] = "failed"
        summary["paper_quality_failure"] = (
            f"{previous}; {reason}" if previous else reason
        )
        summary["figure_plot_error"] = f"{type(exc).__name__}: {exc}"
    tables = {
        "curve": {
            "kappa": kappas,
            "soft_occupancy": arrays["soft_occupancy"],
            "standard_error": arrays["stderr"],
            "optimizer_valid_fraction": arrays["optimizer_valid_fraction"],
        }
    }
    if kcbs.constraint_policy == "feasible_slsqp":
        tables["curve"].update(
            {
                "valid_trajectory_count": arrays["valid_trajectory_counts"],
                "masked_trajectory_count": arrays[
                    "masked_trajectory_counts"
                ],
                "trajectory_valid_fraction": arrays[
                    "trajectory_valid_fractions"
                ],
            }
        )
    return arrays, summary, figures, tables
