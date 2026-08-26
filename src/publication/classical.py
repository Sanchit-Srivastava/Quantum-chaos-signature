"""Classical kicked-top portraits for the submitted phase-space comparison."""

from __future__ import annotations

import numpy as np

from src.classical.ftle import classical_map_step


def classical_trajectory_grid(
    *,
    p: float,
    kappa: float,
    grid_size: int = 17,
    n_steps: int = 400,
) -> dict[str, np.ndarray]:
    """Evolve a regular angular grid under the classical kicked-top map."""

    if grid_size < 2:
        raise ValueError("grid_size must be at least 2")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")

    theta_initial = np.linspace(0.0, np.pi, grid_size)
    phi_initial = np.linspace(-np.pi, np.pi, grid_size)
    theta_mesh, phi_mesh = np.meshgrid(theta_initial, phi_initial, indexing="ij")

    x = (np.sin(theta_mesh) * np.cos(phi_mesh)).ravel()
    y = (np.sin(theta_mesh) * np.sin(phi_mesh)).ravel()
    z = np.cos(theta_mesh).ravel()
    theta_trajectories = np.empty((x.size, n_steps + 1), dtype=float)
    phi_trajectories = np.empty((x.size, n_steps + 1), dtype=float)
    theta_trajectories[:, 0] = theta_mesh.ravel()
    phi_trajectories[:, 0] = phi_mesh.ravel()

    alpha = float(np.pi * p)
    for time_index in range(1, n_steps + 1):
        x, y, z = classical_map_step(x, y, z, alpha, float(kappa))
        radius = np.sqrt(x * x + y * y + z * z)
        x, y, z = x / radius, y / radius, z / radius
        theta_trajectories[:, time_index] = np.arccos(np.clip(z, -1.0, 1.0))
        phi_trajectories[:, time_index] = np.arctan2(y, x)

    return {
        "theta_initial": theta_initial,
        "phi_initial": phi_initial,
        "theta_trajectories": theta_trajectories,
        "phi_trajectories": phi_trajectories,
    }


def plot_classical_portrait(
    theta_trajectories: np.ndarray,
    phi_trajectories: np.ndarray,
    *,
    marker_size: float = 0.25,
    marker_alpha: float = 0.25,
):
    """Plot an unwrapped spherical phase portrait in manuscript style."""

    import matplotlib.pyplot as plt

    theta = np.asarray(theta_trajectories, dtype=float)
    phi = np.asarray(phi_trajectories, dtype=float)
    if theta.shape != phi.shape or theta.ndim != 2:
        raise ValueError("trajectory arrays must be two-dimensional with equal shape")

    fig, ax = plt.subplots(figsize=(6.8, 6.6))
    ax.scatter(
        phi.ravel(),
        theta.ravel(),
        c="red",
        s=float(marker_size),
        alpha=float(marker_alpha),
        linewidths=0,
        rasterized=True,
    )
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0.0, np.pi)
    ax.set_xlabel(r"$\phi$", fontsize=15)
    ax.set_ylabel(r"$\theta$", fontsize=15)
    ax.set_xticks([-np.pi, -np.pi / 2.0, 0.0, np.pi / 2.0, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    ax.set_yticks([0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0, np.pi])
    ax.set_yticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.grid(True, alpha=0.2, linestyle="--")
    fig.tight_layout()
    return fig


def run_classical(
    config: dict, seed: int, workers: int
) -> tuple[dict, dict, dict, dict]:
    """Run one classical phase-space panel from its YAML parameters."""

    del seed, workers
    params = config["parameters"]
    p = float(params["p"])
    kappa = float(params["kappa"])
    grid_size = int(params["grid_size"])
    n_steps = int(params["n_steps"])
    arrays = classical_trajectory_grid(
        p=p, kappa=kappa, grid_size=grid_size, n_steps=n_steps
    )
    arrays.update(
        {"p": p, "kappa": kappa, "grid_size": grid_size, "n_steps": n_steps}
    )
    figure_name = str(config.get("figure_name", "classical_portrait"))
    figures = {
        figure_name: plot_classical_portrait(
            arrays["theta_trajectories"],
            arrays["phi_trajectories"],
            marker_size=float(params.get("marker_size", 0.25)),
            marker_alpha=float(params.get("marker_alpha", 0.25)),
        )
    }
    n_trajectories, n_times = arrays["theta_trajectories"].shape
    tables = {
        "trajectories": {
            "trajectory": np.repeat(np.arange(n_trajectories), n_times),
            "time": np.tile(np.arange(n_times), n_trajectories),
            "theta": arrays["theta_trajectories"],
            "phi": arrays["phi_trajectories"],
        }
    }
    summary = {
        "initial_conditions": n_trajectories,
        "points_plotted": n_trajectories * n_times,
        "physical_precession_angle": float(np.pi * p),
    }
    return arrays, summary, figures, tables
