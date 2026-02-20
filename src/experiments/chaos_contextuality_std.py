"""Chaos-Contextuality Std Metric (K_std).

This experiment computes K_std, the simplified chaos-contextuality metric.

The Metric
==========
K_std = R_decay × std_K

Where:
- R_decay = 1 - R_mean = 1 - <|<psi_0|psi_t>|^2>: Return probability decay
- std_K = std(K(t)): Standard deviation of KCBS violation over time

Mathematical Equivalence
========================
K_std is the simplified form of K_chaos:
  K_chaos = mean_K × R_decay × CV_K
          = mean_K × R_decay × (std_K / mean_K)
          = R_decay × std_K
          = K_std

The mean contextuality cancels out, revealing that K_chaos really measures:
"Contextuality fluctuations weighted by dynamical exploration"

Physical Interpretation
=======================
- std_K high: Contextuality varies over time (state visits different regions)
- R_decay high: State actually moves (not a fixed point)
- K_std high: Both conditions met → chaotic dynamics

| Point Type     | std_K | R_decay | K_std |
|----------------|-------|---------|-------|
| Fixed point    | 0     | 0       | LOW   |
| Periodic orbit | low   | medium  | LOW   |
| Chaotic sea    | high  | high    | HIGH  |

Config Parameters
-----------------
- p (float): Precession parameter (rotation angle = pi*p)
- k (float): Kick strength / chaoticity parameter
- n_iterations (int): Trajectory length
- resolution (int): Grid resolution
- n_trials (int): KCBS optimizer restarts
- warm_start (bool): Use previous solution as initial guess
- tol (float): KCBS tolerance
- overlay_classical (bool): Overlay classical phase space portrait

Spherical Plot Parameters
-------------------------
- sphere_plot (bool): Enable spherical (Bloch sphere) visualization (default: False)
- sphere_cmap (str): Colormap for spherical plots (default: "magma")
- sphere_view_elev (float): Elevation angle for views (default: 20.0)
- sphere_view_azim (float): Base azimuth angle (default: 45.0)
- sphere_view_layout (str): "single", "dual", or "quad" (default: "quad")
- sphere_ortho (bool): Use orthographic projection (default: True)
- sphere_silhouette (bool): Draw sphere rim outline (default: True)
- sphere_silhouette_color (str): Color for silhouette (default: "0.3")
- sphere_silhouette_alpha (float): Alpha for silhouette (default: 0.6)
- sphere_silhouette_linewidth (float): Line width for silhouette (default: 1.5)
- sphere_radius_offset (float): Offset to lift data off sphere (default: 0.005)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import time

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy import stats

from src.config import RunConfig
from src.run_context import RunContext
from src.utils.unified_output import UnifiedOutput

__all__ = ["run_chaos_contextuality_std"]


# ---------------------------------------------------------------------------
# Spherical plotting helpers (adapted from classical_phase_space.py)
# ---------------------------------------------------------------------------


def _draw_sphere_silhouette(
    ax: Any,
    *,
    elev: float,
    azim: float,
    color: str = "0.3",
    alpha: float = 0.6,
    linewidth: float = 1.5,
    n_points: int = 200,
) -> None:
    """Draw a silhouette rim of the unit sphere as seen from the given viewpoint."""
    elev_rad = np.radians(elev)
    azim_rad = np.radians(azim)

    view_x = np.cos(elev_rad) * np.cos(azim_rad)
    view_y = np.cos(elev_rad) * np.sin(azim_rad)
    view_z = np.sin(elev_rad)

    if abs(view_z) < 0.9:
        up = np.array([0.0, 0.0, 1.0])
    else:
        up = np.array([1.0, 0.0, 0.0])

    view_vec = np.array([view_x, view_y, view_z])
    v1 = up - np.dot(up, view_vec) * view_vec
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(view_vec, v1)

    t = np.linspace(0, 2 * np.pi, n_points)
    circle_x = v1[0] * np.cos(t) + v2[0] * np.sin(t)
    circle_y = v1[1] * np.cos(t) + v2[1] * np.sin(t)
    circle_z = v1[2] * np.cos(t) + v2[2] * np.sin(t)

    ax.plot(
        circle_x,
        circle_y,
        circle_z,
        color=color,
        alpha=alpha,
        linewidth=linewidth,
        zorder=1,
    )


def _draw_axis_indicator(
    ax: Any,
    *,
    elev: float,
    azim: float,
    position: str = "lower_left",
    length: float = 0.35,
    arrow_alpha: float = 0.9,
    label_fontsize: int = 10,
    show_labels: bool = True,
) -> None:
    """Draw a small x,y,z axis indicator in a corner of the 3D plot.

    Args:
        ax: The 3D axes object
        elev: View elevation angle in degrees
        azim: View azimuth angle in degrees
        position: Corner position - 'lower_left', 'lower_right', 'upper_left', 'upper_right'
        length: Length of each axis arrow (as fraction of axis limits)
        arrow_alpha: Transparency of arrows
        label_fontsize: Font size for axis labels
        show_labels: Whether to show x,y,z labels
    """
    # Get axis limits to determine scale
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    zlim = ax.get_zlim()

    # Calculate offset based on position - placed outside the sphere (radius ~1.0)
    offset_map = {
        "lower_left": (-1.25, -1.25, -1.25),
        "lower_right": (1.25, -1.25, -1.25),
        "upper_left": (-1.25, -1.25, 1.25),
        "upper_right": (1.25, -1.25, 1.25),
    }
    base_x, base_y, base_z = offset_map.get(position, (-1.25, -1.25, -1.25))

    # Scale length to axis range
    scale = (xlim[1] - xlim[0]) * length

    # Colors for each axis (RGB for XYZ)
    colors = {"x": "#E24A33", "y": "#348ABD", "z": "#188487"}

    # Draw arrows using quiver
    for axis, direction, color in [
        ("x", (1, 0, 0), colors["x"]),
        ("y", (0, 1, 0), colors["y"]),
        ("z", (0, 0, 1), colors["z"]),
    ]:
        ax.quiver(
            base_x,
            base_y,
            base_z,
            direction[0] * scale,
            direction[1] * scale,
            direction[2] * scale,
            color=color,
            alpha=arrow_alpha,
            arrow_length_ratio=0.25,
            linewidth=2.0,
        )

        # Add labels
        if show_labels:
            label_offset = 1.3  # Position label slightly beyond arrow tip
            ax.text(
                base_x + direction[0] * scale * label_offset,
                base_y + direction[1] * scale * label_offset,
                base_z + direction[2] * scale * label_offset,
                axis,
                fontsize=label_fontsize,
                color=color,
                ha="center",
                va="center",
                fontweight="bold",
            )


def _spherical_to_cartesian(
    theta: np.ndarray, phi: np.ndarray, r: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert spherical (theta, phi) to Cartesian (x, y, z)."""
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return x, y, z


def _plot_k_std_sphere(
    *,
    theta: np.ndarray,
    phi: np.ndarray,
    data: np.ndarray,
    p: float,
    k: float,
    n_iterations: int,
    cmap: str = "magma",
    view_elev: float = 20.0,
    view_azim: float = 45.0,
    view_layout: str = "quad",
    ortho: bool = True,
    silhouette: bool = True,
    silhouette_color: str = "0.3",
    silhouette_alpha: float = 0.6,
    silhouette_linewidth: float = 1.5,
    title_prefix: str = r"$K_{\mathrm{std}}$",
    radius_offset: float = 0.005,
    axis_indicator: bool = True,
    axis_indicator_position: str = "lower_left",
    axis_indicator_length: float = 0.15,
) -> plt.Figure:
    """Plot K_std (or any metric) data on the unit sphere with multiple views.

    Args:
        theta: 1D array of theta values (polar angle, 0 to pi)
        phi: 1D array of phi values (azimuthal angle, -pi to pi)
        data: 2D array of shape (len(theta), len(phi)) with metric values
        p: QKT precession parameter
        k: QKT kick strength
        n_iterations: number of iterations used
        cmap: colormap name
        view_elev: elevation angle for views
        view_azim: base azimuth angle
        view_layout: "single", "dual", or "quad"
        ortho: use orthographic projection
        silhouette: draw sphere rim outline
        silhouette_color: color for silhouette
        silhouette_alpha: alpha for silhouette
        silhouette_linewidth: line width for silhouette
        title_prefix: prefix for the plot title
        radius_offset: offset to lift data slightly off sphere surface
        axis_indicator: draw x,y,z axis indicator arrows
        axis_indicator_position: corner position for axis arrows
        axis_indicator_length: length of axis arrows as fraction of view

    Returns:
        matplotlib Figure
    """
    # Create mesh grid for sphere surface
    PHI, THETA = np.meshgrid(phi, theta)

    # Convert to Cartesian
    r = 1.0 + radius_offset
    X, Y, Z = _spherical_to_cartesian(THETA, PHI, r=r)

    # Normalize data for colormap
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    if vmin == vmax:
        vmax = vmin + 0.01
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    cmap_obj = plt.get_cmap(cmap)

    # Create colors array from data
    colors = cmap_obj(norm(data))

    # Setup layout
    layout = str(view_layout).strip().lower()
    if layout in ("", "none"):
        layout = "single"
    if layout not in {"single", "dual", "quad"}:
        raise ValueError(f"Invalid view_layout: {view_layout!r}")

    if layout == "single":
        fig = plt.figure(figsize=(8.5, 7.0))
        axes = [fig.add_subplot(1, 1, 1, projection="3d")]
        views = [(float(view_elev), float(view_azim))]
    elif layout == "dual":
        fig = plt.figure(figsize=(12.5, 6.0))
        axes = [
            fig.add_subplot(1, 2, 1, projection="3d"),
            fig.add_subplot(1, 2, 2, projection="3d"),
        ]
        views = [
            (float(view_elev), float(view_azim)),
            (float(view_elev), float(view_azim) + 180.0),
        ]
    else:  # quad
        fig = plt.figure(figsize=(12.0, 10.0))
        axes = [
            fig.add_subplot(2, 2, 1, projection="3d"),
            fig.add_subplot(2, 2, 2, projection="3d"),
            fig.add_subplot(2, 2, 3, projection="3d"),
            fig.add_subplot(2, 2, 4, projection="3d"),
        ]
        base_az = float(view_azim)
        views = [
            (float(view_elev), base_az),
            (float(view_elev), base_az + 90.0),
            (float(view_elev), base_az + 180.0),
            (float(view_elev), base_az + 270.0),
        ]

    for idx_ax, ax in enumerate(axes):
        ax3d: Any = ax
        current_elev, current_azim = views[idx_ax]

        # Set orthographic projection if available
        if ortho and hasattr(ax3d, "set_proj_type"):
            try:
                ax3d.set_proj_type("ortho")
            except Exception:
                pass

        # Plot the colored sphere surface
        ax3d.plot_surface(
            X,
            Y,
            Z,
            facecolors=colors,
            rstride=1,
            cstride=1,
            linewidth=0,
            antialiased=True,
            shade=False,
        )

        # Draw silhouette rim
        if silhouette:
            _draw_sphere_silhouette(
                ax3d,
                elev=current_elev,
                azim=current_azim,
                color=silhouette_color,
                alpha=silhouette_alpha,
                linewidth=silhouette_linewidth,
            )

        # Draw axis indicator
        if axis_indicator:
            _draw_axis_indicator(
                ax3d,
                elev=current_elev,
                azim=current_azim,
                position=axis_indicator_position,
                length=axis_indicator_length,
            )

        # Configure axes
        ax3d.set_xlim(-1.05, 1.05)
        ax3d.set_ylim(-1.05, 1.05)
        ax3d.set_zlim(-1.05, 1.05)

        try:
            ax3d.set_box_aspect((1.0, 1.0, 1.0))
        except Exception:
            pass

        try:
            ax3d.set_axis_off()
        except Exception:
            pass

        ax3d.set_xticks([])
        ax3d.set_yticks([])
        ax3d.set_zticks([])
        ax3d.grid(False)

        try:
            ax3d.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
            ax3d.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
            ax3d.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        except Exception:
            pass

        ax3d.view_init(elev=current_elev, azim=current_azim)

    # Add colorbar - position it manually to avoid overlap with right panels
    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    # Create a dedicated axes for the colorbar on the right side
    if layout == "quad":
        cbar_ax = fig.add_axes((0.92, 0.15, 0.02, 0.7))
        cbar = fig.colorbar(sm, cax=cbar_ax)
    else:
        cbar = fig.colorbar(sm, ax=axes, shrink=0.6, aspect=20, pad=0.08)
    cbar.set_label(title_prefix, fontsize=12)

    # Title
    fig.suptitle(
        f"{title_prefix} on Bloch Sphere\n(p={p}, k={k}, N={n_iterations})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    # Adjust subplot positions to leave room for colorbar
    if layout == "quad":
        fig.subplots_adjust(
            left=0.02, right=0.88, top=0.92, bottom=0.05, wspace=-0.1, hspace=0.05
        )
    else:
        fig.subplots_adjust(
            left=0.02, right=0.88, top=0.90, bottom=0.05, wspace=0.05, hspace=0.1
        )

    return fig


def _compute_k_std_metrics(
    theta: float,
    phi: float,
    U_cache: List[np.ndarray],
    n_trials: int = 5,
    warm_start: bool = True,
    tol: float = 0.01,
) -> Dict[str, float]:
    """Compute K_std and component metrics for one initial condition."""
    from src.qkt.scs_states import scs
    from src.kcbs.optimize import kcbs_violation_result

    CLASSICAL_BOUND = 2.0
    NORMALIZATION = float(np.sqrt(5) - 2.0)

    # Initial state
    psi0 = scs(theta, phi)
    eigvals, eigvecs = np.linalg.eigh(psi0)
    idx = np.argmax(eigvals)
    psi0_vec = eigvecs[:, idx]

    # Storage
    K_series = []
    R_series = []

    # Evolve and compute
    last_params = None

    for U in U_cache:
        psi = U @ psi0_vec
        psi = psi / np.linalg.norm(psi)

        # Return probability
        R = np.abs(np.vdot(psi0_vec, psi)) ** 2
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
            beta_norm = min(1.0, max(0.0, (S - CLASSICAL_BOUND) / NORMALIZATION))
        else:
            beta_norm = 0.0
        K_series.append(beta_norm)

    # Aggregate metrics
    results = {}

    # Contextuality statistics
    K_arr = np.array(K_series)
    mean_K = float(np.mean(K_arr))
    std_K = float(np.std(K_arr))

    results["mean_K"] = mean_K
    results["std_K"] = std_K

    # Return probability metrics
    R_arr = np.array(R_series)
    R_mean = float(np.mean(R_arr))
    R_decay = 1.0 - R_mean

    results["R_mean"] = R_mean
    results["R_decay"] = R_decay

    # PRIMARY METRIC: K_std = R_decay * std_K
    K_std = R_decay * std_K
    results["K_std"] = K_std

    return results


def _process_grid_point(args: Tuple) -> Tuple[int, int, Dict[str, float]]:
    """Process one grid point."""
    (i, j, theta, phi, U_cache, n_trials, warm_start, tol) = args
    metrics = _compute_k_std_metrics(
        theta,
        phi,
        U_cache,
        n_trials=n_trials,
        warm_start=warm_start,
        tol=tol,
    )
    return (i, j, metrics)


def run_chaos_contextuality_std(cfg: RunConfig, ctx: RunContext) -> None:
    """Compute K_std metric over phase space."""
    from src.systems.qkt.unitary import U_qkt
    from src.utils.parallel import run_parallel_unordered, resolve_workers
    from tqdm import tqdm

    start = time.time()
    output = UnifiedOutput("chaos_contextuality_std", Path("results"))

    # Parameters
    p = float(cfg.params.get("p", 0.5))
    k = float(cfg.params.get("k", 2.5))
    n_iterations = int(cfg.params.get("n_iterations", 100))
    resolution = int(cfg.params.get("resolution", 31))

    n_trials = int(cfg.params.get("n_trials", cfg.n_trials))
    warm_start = bool(cfg.params.get("warm_start", True))
    tol = float(cfg.params.get("tol", 1e-2))
    workers = cfg.params.get("workers")

    overlay_classical = bool(cfg.params.get("overlay_classical", True))
    overlay_grid_size = int(cfg.params.get("overlay_grid_size", 17))
    overlay_n_iterations = int(cfg.params.get("overlay_n_iterations", 400))
    overlay_marker_size = float(cfg.params.get("overlay_marker_size", 0.3))
    overlay_marker_alpha = float(cfg.params.get("overlay_marker_alpha", 0.25))
    overlay_color = str(cfg.params.get("overlay_color", "white"))

    # Spherical plot configuration
    sphere_plot = bool(cfg.params.get("sphere_plot", False))
    sphere_cmap = str(cfg.params.get("sphere_cmap", "magma"))
    sphere_view_elev = float(cfg.params.get("sphere_view_elev", 20.0))
    sphere_view_azim = float(cfg.params.get("sphere_view_azim", 45.0))
    sphere_view_layout = str(cfg.params.get("sphere_view_layout", "quad"))
    sphere_ortho = bool(cfg.params.get("sphere_ortho", True))
    sphere_silhouette = bool(cfg.params.get("sphere_silhouette", True))
    sphere_silhouette_color = str(cfg.params.get("sphere_silhouette_color", "0.3"))
    sphere_silhouette_alpha = float(cfg.params.get("sphere_silhouette_alpha", 0.6))
    sphere_silhouette_linewidth = float(
        cfg.params.get("sphere_silhouette_linewidth", 1.5)
    )
    sphere_radius_offset = float(cfg.params.get("sphere_radius_offset", 0.005))

    # Grid
    theta = np.linspace(0, np.pi, resolution)
    phi = np.linspace(-np.pi, np.pi, resolution)

    # Precompute cumulative unitaries
    U_single = U_qkt(p, k, 1)
    U_cache = []
    U_cumulative = np.eye(3, dtype=complex)
    for n in range(n_iterations):
        U_cumulative = U_single @ U_cumulative
        U_cache.append(U_cumulative.copy())

    # Metric storage
    metric_names = ["K_std", "std_K", "mean_K", "R_mean", "R_decay"]
    grids = {name: np.zeros((resolution, resolution)) for name in metric_names}

    # Prepare arguments
    args = [
        (i, j, theta[i], phi[j], U_cache, n_trials, warm_start, tol)
        for i in range(resolution)
        for j in range(resolution)
    ]

    n_workers = resolve_workers(workers)
    total = resolution * resolution

    print("=" * 70)
    print("CHAOS-CONTEXTUALITY STD: K_std = R_decay × std_K")
    print("=" * 70)
    print(
        f"\nParameters: p={p}, k={k}, N={n_iterations}, grid={resolution}x{resolution}"
    )
    print()

    # Process grid
    if n_workers > 1:
        for i, j, metrics in tqdm(
            run_parallel_unordered(
                _process_grid_point, args, workers=n_workers, progress=False
            ),
            total=total,
            desc="Computing K_std",
        ):
            for name in metric_names:
                if name in metrics:
                    grids[name][i, j] = metrics[name]
    else:
        for tup in tqdm(args, desc="Computing K_std"):
            i, j, metrics = _process_grid_point(tup)
            for name in metric_names:
                if name in metrics:
                    grids[name][i, j] = metrics[name]

    # Analysis
    correlations = {}
    pairs = [("K_std", "mean_K"), ("K_std", "std_K"), ("K_std", "R_decay")]
    for m1, m2 in pairs:
        g1 = grids[m1].flatten()
        g2 = grids[m2].flatten()
        mask = np.isfinite(g1) & np.isfinite(g2)
        if np.sum(mask) > 10:
            result = stats.pearsonr(g1[mask], g2[mask])
            r_val = (
                float(result.statistic)
                if hasattr(result, "statistic")
                else float(result[0])
            )
            correlations[f"{m1}_vs_{m2}"] = r_val

    # Summary statistics
    summary = {}
    for name in metric_names:
        g = grids[name]
        valid = g[np.isfinite(g)]
        if len(valid) > 0:
            summary[f"{name}_mean"] = float(np.mean(valid))
            summary[f"{name}_std"] = float(np.std(valid))
            summary[f"{name}_min"] = float(np.min(valid))
            summary[f"{name}_max"] = float(np.max(valid))

    # Plotting helper
    def _add_classical_overlay(ax):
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

        all_phi_pts, all_theta_pts = [], []
        for theta_0 in theta_grid:
            for phi_0 in phi_grid:
                x, y, z = spherical_to_cartesian(float(theta_0), float(phi_0))
                for _ in range(overlay_n_iterations):
                    x, y, z = evolve_classical_point(x, y, z, alpha, k)
                    theta_c, phi_c = cartesian_to_spherical(x, y, z)
                    all_theta_pts.append(float(theta_c))
                    all_phi_pts.append(float(phi_c))

        if all_phi_pts:
            ax.scatter(
                all_phi_pts,
                all_theta_pts,
                c=overlay_color,
                s=overlay_marker_size,
                alpha=overlay_marker_alpha,
                zorder=1,
            )

    # Main plot
    fig, ax = plt.subplots(figsize=(10, 8))
    data = grids["K_std"]
    vmin, vmax = np.nanmin(data), np.nanmax(data)
    if vmin == vmax:
        vmax = vmin + 0.01

    cs = ax.contourf(phi, theta, data, levels=30, cmap="magma", vmin=vmin, vmax=vmax)
    plt.colorbar(cs, ax=ax, label=r"$K_{\mathrm{std}}$")
    ax.set_title(
        r"$K_{\mathrm{std}} = (1-R_{\mathrm{mean}}) \times \sigma_K$"
        + f"\n(p={p}, k={k}, N={n_iterations})"
    )
    ax.set_xlabel(r"$\phi$")
    ax.set_ylabel(r"$\theta$")
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0, np.pi)
    ax.set_xticks([-np.pi, 0, np.pi])
    ax.set_xticklabels([r"$-\pi$", "0", r"$\pi$"])
    ax.set_yticks([0, np.pi / 2, np.pi])
    ax.set_yticklabels(["0", r"$\pi/2$", r"$\pi$"])
    _add_classical_overlay(ax)
    plt.tight_layout()
    plot_path = output.save_plot(fig, suffix="_K_std")

    # Component comparison plot
    fig2, axes = plt.subplots(1, 3, figsize=(15, 5))
    plot_specs = [
        ("K_std", r"$K_{\mathrm{std}}$", "magma"),
        ("std_K", r"$\sigma_K$", "viridis"),
        ("R_decay", r"$1 - R_{\mathrm{mean}}$", "plasma"),
    ]
    for ax, (metric, title, cmap) in zip(axes.flatten(), plot_specs):
        data = grids[metric]
        vmin, vmax = np.nanmin(data), np.nanmax(data)
        if vmin == vmax:
            vmax = vmin + 0.01
        cs = ax.contourf(phi, theta, data, levels=25, cmap=cmap, vmin=vmin, vmax=vmax)
        plt.colorbar(cs, ax=ax)
        ax.set_title(title)
        ax.set_xlabel(r"$\phi$")
        ax.set_ylabel(r"$\theta$")
        ax.set_xlim(-np.pi, np.pi)
        ax.set_ylim(0, np.pi)
        _add_classical_overlay(ax)

    plt.suptitle(f"K_std Components (p={p}, k={k})", fontsize=14)
    plt.tight_layout()
    plot_path_comp = output.save_plot(fig2, suffix="_components")

    # Independence from mean_K plot
    fig3, ax = plt.subplots(figsize=(8, 6))
    x = grids["mean_K"].flatten()
    y = grids["K_std"].flatten()
    c = grids["R_decay"].flatten()
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(c)
    sc = ax.scatter(x[mask], y[mask], c=c[mask], alpha=0.5, s=10, cmap="coolwarm")
    plt.colorbar(sc, ax=ax, label=r"$R_{\mathrm{decay}}$")
    ax.set_xlabel(r"$\langle K \rangle$ (Mean Contextuality)")
    ax.set_ylabel(r"$K_{\mathrm{std}}$")
    r_val = correlations.get("K_std_vs_mean_K", float("nan"))
    ax.set_title(f"K_std vs mean_K (r={r_val:.3f})\nShould be LOW - mean_K cancels out")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path_scatter = output.save_plot(fig3, suffix="_scatter")

    # Spherical plots (if enabled)
    plot_path_sphere = None
    plot_path_sphere_comp = None

    if sphere_plot:
        # Main K_std spherical plot
        fig_sphere = _plot_k_std_sphere(
            theta=theta,
            phi=phi,
            data=grids["K_std"],
            p=p,
            k=k,
            n_iterations=n_iterations,
            cmap=sphere_cmap,
            view_elev=sphere_view_elev,
            view_azim=sphere_view_azim,
            view_layout=sphere_view_layout,
            ortho=sphere_ortho,
            silhouette=sphere_silhouette,
            silhouette_color=sphere_silhouette_color,
            silhouette_alpha=sphere_silhouette_alpha,
            silhouette_linewidth=sphere_silhouette_linewidth,
            title_prefix=r"$K_{\mathrm{std}}$",
            radius_offset=sphere_radius_offset,
        )
        plot_path_sphere = output.save_plot(fig_sphere, suffix="_K_std_sphere")
        plt.close(fig_sphere)

        # Component spherical plots (K_std, std_K, R_decay) - 4-panel each
        sphere_plot_specs = [
            ("K_std", r"$K_{\mathrm{std}}$", "magma"),
            ("std_K", r"$\sigma_K$", "viridis"),
            ("R_decay", r"$1 - R_{\mathrm{mean}}$", "plasma"),
        ]

        # Create a combined figure with 3 rows x 4 columns for components
        fig_sphere_comp = plt.figure(figsize=(16, 12))

        for row_idx, (metric, title, cmap) in enumerate(sphere_plot_specs):
            base_az = float(sphere_view_azim)
            views = [
                (float(sphere_view_elev), base_az),
                (float(sphere_view_elev), base_az + 90.0),
                (float(sphere_view_elev), base_az + 180.0),
                (float(sphere_view_elev), base_az + 270.0),
            ]

            data_metric = grids[metric]
            vmin, vmax = np.nanmin(data_metric), np.nanmax(data_metric)
            if vmin == vmax:
                vmax = vmin + 0.01
            norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
            cmap_obj = plt.get_cmap(cmap)

            # Create mesh grid for sphere surface
            PHI, THETA = np.meshgrid(phi, theta)
            r = 1.0 + sphere_radius_offset
            X = r * np.sin(THETA) * np.cos(PHI)
            Y = r * np.sin(THETA) * np.sin(PHI)
            Z = r * np.cos(THETA)
            colors = cmap_obj(norm(data_metric))

            for col_idx in range(4):
                ax_idx = row_idx * 4 + col_idx + 1
                ax3d = fig_sphere_comp.add_subplot(3, 4, ax_idx, projection="3d")

                if sphere_ortho and hasattr(ax3d, "set_proj_type"):
                    try:
                        ax3d.set_proj_type("ortho")
                    except Exception:
                        pass

                ax3d.plot_surface(
                    X,
                    Y,
                    Z,
                    facecolors=colors,
                    rstride=1,
                    cstride=1,
                    linewidth=0,
                    antialiased=True,
                    shade=False,
                )

                current_elev, current_azim = views[col_idx]
                if sphere_silhouette:
                    _draw_sphere_silhouette(
                        ax3d,
                        elev=current_elev,
                        azim=current_azim,
                        color=sphere_silhouette_color,
                        alpha=sphere_silhouette_alpha,
                        linewidth=sphere_silhouette_linewidth,
                    )

                # Draw axis indicator
                _draw_axis_indicator(
                    ax3d,
                    elev=current_elev,
                    azim=current_azim,
                    position="lower_left",
                    length=0.15,
                )

                ax3d.set_xlim(-1.05, 1.05)
                ax3d.set_ylim(-1.05, 1.05)
                ax3d.set_zlim(-1.05, 1.05)
                try:
                    ax3d.set_box_aspect((1.0, 1.0, 1.0))
                except Exception:
                    pass
                try:
                    ax3d.set_axis_off()
                except Exception:
                    pass
                ax3d.set_xticks([])
                ax3d.set_yticks([])
                ax3d.set_zticks([])
                ax3d.grid(False)

                ax3d.view_init(elev=current_elev, azim=current_azim)

                # Add row label on first column
                if col_idx == 0:
                    ax3d.set_ylabel(title, fontsize=10, labelpad=10)

            # Add colorbar for this row
            sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
            sm.set_array([])
            # Position colorbar to the right of each row
            cbar_ax = fig_sphere_comp.add_axes(
                (0.92, 0.70 - row_idx * 0.28, 0.015, 0.20)
            )
            cbar = fig_sphere_comp.colorbar(sm, cax=cbar_ax)
            cbar.set_label(title, fontsize=9)

        fig_sphere_comp.suptitle(
            f"K_std Components on Bloch Sphere\n(p={p}, k={k}, N={n_iterations})",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        fig_sphere_comp.tight_layout(rect=(0.0, 0.0, 0.90, 0.95))
        plot_path_sphere_comp = output.save_plot(
            fig_sphere_comp, suffix="_components_sphere"
        )
        plt.close(fig_sphere_comp)

    # Save data
    data_dict = {
        "theta": theta,
        "phi": phi,
        "p": p,
        "k": k,
        "n_iterations": n_iterations,
        "resolution": resolution,
    }
    data_dict.update({f"grid_{name}": grids[name] for name in metric_names})
    data_dict.update(correlations)
    data_dict.update(summary)
    data_path = output.save_data(**data_dict)

    # Log
    runtime = time.time() - start
    output.append_to_log(
        title=f"Chaos-Contextuality Std (p={p}, k={k})",
        parameters={
            "p": p,
            "k": k,
            "n_iterations": n_iterations,
            "resolution": resolution,
            "n_trials": n_trials,
            "sphere_plot": sphere_plot,
        },
        results={
            **correlations,
            "K_std_mean": summary.get("K_std_mean"),
            "K_std_max": summary.get("K_std_max"),
        },
        plot_path=plot_path,
        data_path=data_path,
        runtime=runtime,
    )

    # Print summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(
        f"\n  K_std: {summary.get('K_std_mean', 0):.4f} +/- {summary.get('K_std_std', 0):.4f}"
    )
    print(
        f"         (range: {summary.get('K_std_min', 0):.4f} - {summary.get('K_std_max', 0):.4f})"
    )
    print("\n--- Correlations ---")
    for key, val in correlations.items():
        print(f"  {key}: r = {val:.3f}")

    r_mean_K = correlations.get("K_std_vs_mean_K", float("nan"))
    if np.isfinite(r_mean_K) and abs(r_mean_K) < 0.3:
        print(f"\n  GOOD: K_std is independent of mean_K (r={r_mean_K:.2f})")
        print("        This confirms mean_K cancels out in the formula.")

    print(f"\n  Saved: {plot_path}")
    print(f"         {plot_path_comp}")
    print(f"         {plot_path_scatter}")
    if plot_path_sphere:
        print(f"         {plot_path_sphere}")
    if plot_path_sphere_comp:
        print(f"         {plot_path_sphere_comp}")
    print(f"  Data:  {data_path}")
    print(f"  Runtime: {runtime:.1f}s")
