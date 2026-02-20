"""Hybrid Chaos Metric: K_hybrid = K_std * (1 - Regularity_temporal).

This experiment combines two physically-motivated ingredients:

1) K_std = R_decay * std(beta'(t))
   - R_decay = 1 - <|<psi0|psit>|^2> measures dynamical exploration away from
     the initial state.
   - std(beta') measures amplitude of contextuality fluctuations along the
     trajectory.

2) Regularity_temporal extracted from the *temporal structure* of beta'(t)
   - pair_strength: detects period-4 paired structure (a,a,b,b,...)
   - alt_strength: detects fixed-point alternation (a,0,a,0,...)
   - regularity = max(pair_strength, alt_strength)

The hybrid chaos score is the product

    K_hybrid = K_std * (1 - regularity)

Interpretation:
- Fixed points: R_decay low -> K_std low -> K_hybrid low
- Periodic (incl. period-4): K_std may be nonzero, but regularity high -> suppressed
- Chaotic sea: exploration and fluctuations high, regularity low -> K_hybrid high
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import time

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from src.config import RunConfig
from src.run_context import RunContext
from src.utils.unified_output import UnifiedOutput

__all__ = ["run_temporal_std_hybrid_chaos"]


def _compute_hybrid_metrics(
    theta: float,
    phi: float,
    U_cache: List[np.ndarray],
    *,
    n_trials: int = 5,
    warm_start: bool = True,
    tol: float = 0.01,
    tau_pair: float = 0.1,
    tau_alt: float = 0.1,
    alt_threshold: float = 0.5,
    seed: int | None = None,
) -> Dict[str, float]:
    """Compute K_std, temporal regularity, and the hybrid chaos metric."""
    from src.qkt.scs_states import scs
    from src.kcbs.optimize import kcbs_violation_result

    CLASSICAL_BOUND = 2.0
    NORMALIZATION = float(np.sqrt(5) - 2.0)

    # Initial state vector from spin coherent state density matrix
    rho0 = scs(theta, phi)
    eigvals, eigvecs = np.linalg.eigh(rho0)
    psi0_vec = eigvecs[:, int(np.argmax(eigvals))]

    if seed is not None:
        np.random.seed(seed)

    beta_series: List[float] = []
    R_series: List[float] = []
    last_params = None

    for U in U_cache:
        psi = U @ psi0_vec
        psi = psi / np.linalg.norm(psi)

        # Return probability
        R = float(np.abs(np.vdot(psi0_vec, psi)) ** 2)
        R_series.append(R)

        # KCBS contextuality
        rho = np.outer(psi, psi.conj())
        if warm_start and last_params is not None:
            S_val, params = kcbs_violation_result(
                rho, n_trials=n_trials, x0=np.asarray(last_params)
            )
        else:
            S_val, params = kcbs_violation_result(rho, n_trials=n_trials)

        if params is not None:
            last_params = params

        S = float(S_val) if S_val is not None else CLASSICAL_BOUND
        if S > CLASSICAL_BOUND + tol:
            beta_norm = (S - CLASSICAL_BOUND) / NORMALIZATION
            beta_norm = float(min(1.0, max(0.0, beta_norm)))
        else:
            beta_norm = 0.0
        beta_series.append(beta_norm)

    beta_arr = np.asarray(beta_series, dtype=float)
    mean_beta = float(np.mean(beta_arr))
    median_beta = float(np.median(beta_arr))
    std_beta = float(np.std(beta_arr))

    R_arr = np.asarray(R_series, dtype=float)
    R_mean = float(np.mean(R_arr))
    R_decay = float(1.0 - R_mean)

    # K_std (exploration-weighted contextuality fluctuations)
    K_std = R_decay * std_beta

    # Temporal regularity detection
    consec_diffs = np.abs(beta_arr[:-1] - beta_arr[1:])
    pair_sim_0 = float(np.mean(consec_diffs[::2])) if len(consec_diffs) > 0 else 1.0
    pair_sim_1 = float(np.mean(consec_diffs[1::2])) if len(consec_diffs) > 1 else 1.0
    min_pair_diff = float(min(pair_sim_0, pair_sim_1))
    pair_strength = float(np.exp(-min_pair_diff / float(tau_pair)))

    diff_std = float(np.std(consec_diffs)) if len(consec_diffs) > 1 else 1.0
    diff_mean = float(np.mean(consec_diffs)) if len(consec_diffs) > 0 else 0.0
    if diff_mean > float(alt_threshold):
        alt_strength = float(np.exp(-diff_std / float(tau_alt)))
    else:
        alt_strength = 0.0

    regularity = float(max(pair_strength, alt_strength))
    irregularity = float(1.0 - regularity)

    # For comparison with K_temporal (using mean aggregation)
    K_temporal_mean = mean_beta * irregularity

    # Hybrid metric
    K_hybrid = K_std * irregularity

    return {
        "K_hybrid": float(K_hybrid),
        "K_std": float(K_std),
        "K_temporal_mean": float(K_temporal_mean),
        "mean_beta": float(mean_beta),
        "median_beta": float(median_beta),
        "std_beta": float(std_beta),
        "R_mean": float(R_mean),
        "R_decay": float(R_decay),
        "pair_strength": float(pair_strength),
        "alt_strength": float(alt_strength),
        "regularity": float(regularity),
        "irregularity": float(irregularity),
        "min_pair_diff": float(min_pair_diff),
        "diff_mean": float(diff_mean),
        "diff_std": float(diff_std),
    }


def _process_grid_point(args: Tuple) -> Tuple[int, int, Dict[str, float]]:
    (
        i,
        j,
        theta,
        phi,
        U_cache,
        n_trials,
        warm_start,
        tol,
        tau_pair,
        tau_alt,
        alt_threshold,
        seed,
    ) = args

    metrics = _compute_hybrid_metrics(
        float(theta),
        float(phi),
        U_cache,
        n_trials=int(n_trials),
        warm_start=bool(warm_start),
        tol=float(tol),
        tau_pair=float(tau_pair),
        tau_alt=float(tau_alt),
        alt_threshold=float(alt_threshold),
        seed=seed,
    )
    return (int(i), int(j), metrics)


def run_temporal_std_hybrid_chaos(cfg: RunConfig, ctx: RunContext) -> None:
    """Compute the hybrid chaos metric over phase space."""
    from src.systems.qkt.unitary import U_qkt
    from src.utils.parallel import run_parallel_unordered, resolve_workers
    from tqdm import tqdm

    _ = ctx
    start = time.time()
    output = UnifiedOutput("temporal_std_hybrid_chaos", Path("results"))

    # Parameters
    p = float(cfg.params.get("p", 0.5))
    k = float(cfg.params.get("k", 2.5))
    n_iterations = int(cfg.params.get("n_iterations", 100))
    resolution = int(cfg.params.get("resolution", 31))

    n_trials = int(cfg.params.get("n_trials", cfg.n_trials))
    warm_start = bool(cfg.params.get("warm_start", True))
    tol = float(cfg.params.get("tol", 1e-2))
    workers = cfg.params.get("workers")

    # Temporal parameters
    tau_pair = float(cfg.params.get("tau_pair", 0.1))
    tau_alt = float(cfg.params.get("tau_alt", 0.1))
    alt_threshold = float(cfg.params.get("alt_threshold", 0.5))

    overlay_classical = bool(cfg.params.get("overlay_classical", True))

    # Classical overlay settings
    overlay_grid_size = int(cfg.params.get("overlay_grid_size", 17))
    overlay_n_iterations = int(cfg.params.get("overlay_n_iterations", 400))
    overlay_marker_size = float(cfg.params.get("overlay_marker_size", 0.3))
    overlay_marker_alpha = float(cfg.params.get("overlay_marker_alpha", 0.25))
    overlay_color = str(cfg.params.get("overlay_color", "white"))

    base_seed = cfg.params.get("seed", None)

    # Grid
    theta_arr = np.linspace(0, np.pi, resolution)
    phi_arr = np.linspace(-np.pi, np.pi, resolution)

    # Precompute cumulative unitaries U^n
    U_single = U_qkt(p, k, 1)
    U_cache: List[np.ndarray] = []
    U_cumulative = np.eye(3, dtype=complex)
    for _n in range(n_iterations):
        U_cumulative = U_single @ U_cumulative
        U_cache.append(U_cumulative.copy())

    metric_names = [
        "K_hybrid",
        "K_std",
        "K_temporal_mean",
        "mean_beta",
        "median_beta",
        "std_beta",
        "R_mean",
        "R_decay",
        "pair_strength",
        "alt_strength",
        "regularity",
        "irregularity",
        "min_pair_diff",
        "diff_mean",
        "diff_std",
    ]
    grids = {
        name: np.zeros((resolution, resolution), dtype=float) for name in metric_names
    }

    args = []
    for i in range(resolution):
        for j in range(resolution):
            seed = None
            if base_seed is not None:
                seed = int(base_seed) + i * resolution + j
            args.append(
                (
                    i,
                    j,
                    float(theta_arr[i]),
                    float(phi_arr[j]),
                    U_cache,
                    int(n_trials),
                    bool(warm_start),
                    float(tol),
                    float(tau_pair),
                    float(tau_alt),
                    float(alt_threshold),
                    seed,
                )
            )

    n_workers = resolve_workers(workers)
    total = resolution * resolution

    print("=" * 70)
    print("HYBRID CHAOS METRIC: K_hybrid = (R_decay * std(beta)) * (1 - regularity)")
    print("=" * 70)
    print(f"Parameters: p={p}, k={k}, N={n_iterations}, grid={resolution}x{resolution}")
    print(f"KCBS: n_trials={n_trials}, warm_start={warm_start}, tol={tol}")
    print(
        f"Temporal: tau_pair={tau_pair}, tau_alt={tau_alt}, alt_threshold={alt_threshold}"
    )
    print()

    if n_workers > 1:
        for i, j, metrics in tqdm(
            run_parallel_unordered(
                _process_grid_point, args, workers=n_workers, progress=False
            ),
            total=total,
            desc="Computing K_hybrid",
        ):
            for name in metric_names:
                grids[name][i, j] = float(metrics.get(name, np.nan))
    else:
        for tup in tqdm(args, total=total, desc="Computing K_hybrid"):
            i, j, metrics = _process_grid_point(tup)
            for name in metric_names:
                grids[name][i, j] = float(metrics.get(name, np.nan))

    # Analysis
    correlations: Dict[str, float] = {}
    for m1, m2 in [
        ("K_hybrid", "K_std"),
        ("K_hybrid", "irregularity"),
        ("K_std", "R_decay"),
        ("K_std", "std_beta"),
    ]:
        g1 = grids[m1].ravel()
        g2 = grids[m2].ravel()
        mask = np.isfinite(g1) & np.isfinite(g2)
        if int(np.sum(mask)) > 10:
            r = stats.pearsonr(g1[mask], g2[mask])
            r_val = float(getattr(r, "statistic", r[0]))
            correlations[f"{m1}_vs_{m2}"] = r_val

    summary: Dict[str, float] = {}
    for name in metric_names:
        g = grids[name]
        valid = g[np.isfinite(g)]
        if valid.size:
            summary[f"{name}_mean"] = float(np.mean(valid))
            summary[f"{name}_std"] = float(np.std(valid))
            summary[f"{name}_min"] = float(np.min(valid))
            summary[f"{name}_max"] = float(np.max(valid))

    # Plotting
    def _add_classical_overlay(ax: Any) -> None:
        if not overlay_classical:
            return
        try:
            from src.experiments.classical_phase_space import (
                cartesian_to_spherical,
                evolve_classical_point,
                spherical_to_cartesian,
            )
        except Exception:
            return

        theta_grid = np.linspace(0, np.pi, overlay_grid_size)
        phi_grid = np.linspace(-np.pi, np.pi, overlay_grid_size)
        alpha = p * np.pi

        all_phi_pts: List[float] = []
        all_theta_pts: List[float] = []
        for th0 in theta_grid:
            for ph0 in phi_grid:
                x, y, z = spherical_to_cartesian(float(th0), float(ph0))
                for _ in range(overlay_n_iterations):
                    x, y, z = evolve_classical_point(x, y, z, alpha, k)
                    th_c, ph_c = cartesian_to_spherical(x, y, z)
                    all_theta_pts.append(float(th_c))
                    all_phi_pts.append(float(ph_c))

        if all_phi_pts:
            ax.scatter(
                np.asarray(all_phi_pts),
                np.asarray(all_theta_pts),
                c=overlay_color,
                s=overlay_marker_size,
                alpha=overlay_marker_alpha,
                zorder=1,
            )

    def _plot_contour(metric: str, label: str, *, cmap: str = "magma") -> plt.Figure:
        fig, ax = plt.subplots(figsize=(8, 6))
        data = grids[metric]
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))
        if vmin == vmax:
            vmax = vmin + 1e-3
        cs = ax.contourf(
            phi_arr, theta_arr, data, levels=30, cmap=cmap, vmin=vmin, vmax=vmax
        )
        plt.colorbar(cs, ax=ax, label=label)
        ax.set_xlabel(r"$\phi$")
        ax.set_ylabel(r"$\theta$")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0, np.pi)
        ax.set_xticks([-np.pi, 0, np.pi])
        ax.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
        ax.set_yticks([0, np.pi / 2, np.pi])
        ax.set_yticklabels(["0", r"$\pi/2$", r"$\pi$"])
        _add_classical_overlay(ax)
        fig.tight_layout()
        return fig

    fig_main = _plot_contour("K_hybrid", r"$K_{\mathrm{hybrid}}$")
    plot_path_main = output.get_plot_path(suffix="_K_hybrid")
    fig_main.savefig(plot_path_main, dpi=200, bbox_inches="tight")
    fig_main.savefig(
        plot_path_main.with_suffix(".pdf"), format="pdf", bbox_inches="tight"
    )
    plt.close(fig_main)

    fig_comp, axes = plt.subplots(2, 2, figsize=(14, 12))
    specs = [
        ("K_hybrid", r"$K_{\mathrm{hybrid}}$", "magma"),
        ("K_std", r"$K_{\mathrm{std}}$", "magma"),
        ("irregularity", r"$1-\mathrm{regularity}$", "viridis"),
        ("regularity", r"Regularity", "plasma_r"),
    ]
    for ax, (metric, label, cmap) in zip(axes.ravel(), specs):
        data = grids[metric]
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))
        if vmin == vmax:
            vmax = vmin + 1e-3
        cs = ax.contourf(
            phi_arr, theta_arr, data, levels=25, cmap=cmap, vmin=vmin, vmax=vmax
        )
        plt.colorbar(cs, ax=ax, label=label)
        ax.set_xlabel(r"$\phi$")
        ax.set_ylabel(r"$\theta$")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0, np.pi)
        _add_classical_overlay(ax)
    fig_comp.suptitle(
        f"Hybrid Metric Components (p={p}, k={k}, N={n_iterations})", fontsize=14
    )
    fig_comp.tight_layout()
    plot_path_comp = output.save_plot(fig_comp, suffix="_components")
    plt.close(fig_comp)

    # Save data
    data_dict: Dict[str, Any] = {
        "theta": theta_arr,
        "phi": phi_arr,
        "p": p,
        "k": k,
        "n_iterations": n_iterations,
        "resolution": resolution,
        "n_trials": n_trials,
        "warm_start": warm_start,
        "tol": tol,
        "tau_pair": tau_pair,
        "tau_alt": tau_alt,
        "alt_threshold": alt_threshold,
        "overlay_classical": overlay_classical,
    }
    data_dict.update({f"grid_{name}": grids[name] for name in metric_names})
    data_dict.update(correlations)
    data_dict.update(summary)
    data_path = output.save_data(**data_dict)

    runtime = time.time() - start
    output.append_to_log(
        title=f"Temporal-Std Hybrid Chaos (p={p}, k={k})",
        parameters={
            "p": p,
            "k": k,
            "n_iterations": n_iterations,
            "resolution": resolution,
            "n_trials": n_trials,
            "warm_start": warm_start,
            "tol": tol,
            "tau_pair": tau_pair,
            "tau_alt": tau_alt,
            "alt_threshold": alt_threshold,
        },
        results={
            **correlations,
            "K_hybrid_mean": summary.get("K_hybrid_mean"),
            "K_hybrid_max": summary.get("K_hybrid_max"),
            "K_std_mean": summary.get("K_std_mean"),
        },
        plot_path=plot_path_main,
        data_path=data_path,
        runtime=runtime,
    )

    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(
        f"K_hybrid: {summary.get('K_hybrid_mean', 0):.4f} +/- {summary.get('K_hybrid_std', 0):.4f} "
        f"(range: {summary.get('K_hybrid_min', 0):.4f} - {summary.get('K_hybrid_max', 0):.4f})"
    )
    print(
        f"K_std:    {summary.get('K_std_mean', 0):.4f} +/- {summary.get('K_std_std', 0):.4f} "
        f"(range: {summary.get('K_std_min', 0):.4f} - {summary.get('K_std_max', 0):.4f})"
    )
    print(f"Saved plots: {plot_path_main}")
    print(f"            {plot_path_comp}")
    print(f"Saved data:  {data_path}")
    print(f"Runtime:     {runtime:.1f}s")
