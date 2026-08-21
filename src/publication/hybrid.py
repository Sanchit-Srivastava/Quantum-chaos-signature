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


GRID_METRICS = (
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


@dataclass
class KCBSObservation:
    """One optimized KCBS value and its numerical diagnostics."""

    score: float
    beta: float
    raw_value: float
    penalized_value: float
    penalty: float
    max_adjacent_overlap: float
    n_success: int
    valid: bool
    params: np.ndarray | None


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

    from src.kcbs.optimize import kcbs_violation_result

    result = kcbs_violation_result(
        np.asarray(rho, dtype=complex),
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
        n_success=int(result.n_success),
        valid=valid,
        params=params,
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
    scores = np.full(n_steps, np.nan, dtype=float)
    raw_values = np.full(n_steps, np.nan, dtype=float)
    penalized_values = np.full(n_steps, np.nan, dtype=float)
    penalties = np.full(n_steps, np.nan, dtype=float)
    overlaps = np.full(n_steps, np.nan, dtype=float)
    successes = np.zeros(n_steps, dtype=int)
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
        raw_values[time_index] = observation.raw_value
        penalized_values[time_index] = observation.penalized_value
        penalties[time_index] = observation.penalty
        overlaps[time_index] = observation.max_adjacent_overlap
        successes[time_index] = observation.n_success
        valid[time_index] = observation.valid
        if kcbs.warm_start and observation.params is not None:
            warm_params = observation.params

    metrics = hybrid_components(beta, returns, temporal)
    metrics.update(
        {
            "optimizer_success_fraction": float(np.mean(valid)),
            "max_adjacent_overlap": (
                float(np.nanmax(overlaps))
                if np.any(np.isfinite(overlaps))
                else float("nan")
            ),
            "mean_penalty": (
                float(np.nanmean(penalties))
                if np.any(np.isfinite(penalties))
                else float("nan")
            ),
        }
    )
    return {
        **metrics,
        "beta": beta,
        "return_probabilities": returns,
        "scores": scores,
        "raw_values": raw_values,
        "penalized_values": penalized_values,
        "penalties": penalties,
        "max_adjacent_overlaps": overlaps,
        "optimizer_successes": successes,
        "valid": valid,
    }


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
    series = (
        {
            saved_name: np.asarray(result[result_name])
            for saved_name, result_name in TIME_SERIES_METRICS.items()
        }
        if store_time_series
        else None
    )
    return (
        int(i),
        int(j),
        {name: float(result[name]) for name in GRID_METRICS},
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
    grids = {
        name: np.full((theta_values.size, phi_values.size), np.nan, dtype=float)
        for name in GRID_METRICS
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
        time_series = {
            name: np.full(
                series_shape,
                np.nan if np.issubdtype(dtype, np.floating) else 0,
                dtype=dtype,
            )
            for name, dtype in TIME_SERIES_DTYPES.items()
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

    output = {"theta": theta_values, "phi": phi_values, **grids}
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
    if bool(config.get("require_complete_optimization", False)):
        require_complete_optimization(
            "hybrid field",
            arrays["optimizer_success_fraction"],
            {
                name: arrays[name]
                for name in GRID_METRICS
                if name != "optimizer_success_fraction"
            },
        )

    summary = {
        "hybrid_mean": scalar_summary(arrays["hybrid_mean"]),
        "hybrid_std_historical": scalar_summary(arrays["hybrid_std"]),
        "minimum_optimizer_success_fraction": float(
            np.nanmin(arrays["optimizer_success_fraction"])
        ),
        "maximum_adjacent_overlap": float(np.nanmax(arrays["max_adjacent_overlap"])),
        "kcbs_settings": kcbs,
        "temporal_settings": temporal,
    }
    figure_name = str(config.get("figure_name", "hybrid_field"))
    figures = {
        figure_name: plot_hybrid_field(theta, phi, arrays["hybrid_mean"])
    }
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    tables = {
        "field": {
            "theta": theta_grid,
            "phi": phi_grid,
            "hybrid_mean": arrays["hybrid_mean"],
            "mean_beta": arrays["mean_beta"],
            "return_decay": arrays["return_decay"],
            "regularity": arrays["regularity"],
            "optimizer_valid_fraction": arrays["optimizer_success_fraction"],
            "max_adjacent_overlap": arrays["max_adjacent_overlap"],
        }
    }
    return arrays, summary, figures, tables
