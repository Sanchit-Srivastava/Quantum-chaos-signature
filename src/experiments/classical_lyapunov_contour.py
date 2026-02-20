from __future__ import annotations

from pathlib import Path
from typing import Tuple, List
import time
import numpy as np
import matplotlib.pyplot as plt

from src.config import RunConfig
from src.run_context import RunContext
from src.utils.unified_output import UnifiedOutput
from src.utils.parallel import run_parallel_unordered, resolve_workers

__all__ = ["run_classical_lyapunov_contour", "compute_classical_lyapunov_grid"]


def _angle_between(u: np.ndarray, v: np.ndarray) -> float:
    """Great-circle angular distance between two unit vectors.
    Returns angle in radians in [0, pi].
    """
    d = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return float(np.arccos(d))


def _orthonormal_to(v: np.ndarray) -> np.ndarray:
    """Find a unit vector orthogonal to v (||v|| assumed ~1)."""
    idx = int(np.argmin(np.abs(v)))
    basis = np.zeros(3, dtype=float)
    basis[idx] = 1.0
    w = basis - np.dot(basis, v) * v
    n = np.linalg.norm(w)
    if n < 1e-15:
        basis = np.array([1.0, 0.0, 0.0]) if idx != 0 else np.array([0.0, 1.0, 0.0])
        w = basis - np.dot(basis, v) * v
        n = np.linalg.norm(w)
        if n < 1e-15:
            rnd = np.random.default_rng(0).normal(size=3)
            w = rnd - np.dot(rnd, v) * v
            n = np.linalg.norm(w)
    return w / n


def _renormalize_perturbation(v: np.ndarray, u: np.ndarray, eps: float) -> np.ndarray:
    """Reset perturbed vector u to be at angular distance eps from v along current separation direction.
    Keeps u on the unit sphere.
    """
    w = u - np.dot(u, v) * v
    n = np.linalg.norm(w)
    if n < 1e-18:
        w = _orthonormal_to(v)
    else:
        w = w / n
    u_new = np.cos(eps) * v + np.sin(eps) * w
    return u_new / np.linalg.norm(u_new)


def _evolve_classical_point(
    x: float, y: float, z: float, alpha: float, k: float
) -> Tuple[float, float, float]:
    from src.experiments.classical_phase_space import evolve_classical_point

    return evolve_classical_point(x, y, z, alpha, k)


def _spherical_to_cartesian(theta: float, phi: float) -> Tuple[float, float, float]:
    from src.experiments.classical_phase_space import spherical_to_cartesian

    return spherical_to_cartesian(theta, phi)


def _process_grid_point(args: Tuple) -> Tuple[int, int, float]:
    """Compute largest Lyapunov exponent for one initial condition.

    Args tuple:
      (i, j, theta0, phi0, alpha, k, n_iterations, transient, eps)
    Returns (i, j, lyapunov)
    """
    (i, j, theta0, phi0, alpha, k, n_iterations, transient, eps) = args

    x, y, z = _spherical_to_cartesian(theta0, phi0)
    v = np.array([x, y, z], dtype=float)
    v /= np.linalg.norm(v)

    w = _orthonormal_to(v)
    u = np.cos(eps) * v + np.sin(eps) * w
    u /= np.linalg.norm(u)

    lyap_sum = 0.0

    for n in range(n_iterations):
        vx, vy, vz = _evolve_classical_point(v[0], v[1], v[2], alpha, k)
        ux, uy, uz = _evolve_classical_point(u[0], u[1], u[2], alpha, k)
        v = np.array([vx, vy, vz], dtype=float)
        u = np.array([ux, uy, uz], dtype=float)
        v /= np.linalg.norm(v)
        u /= np.linalg.norm(u)

        delta = _angle_between(v, u)
        if delta < 1e-16:
            u = _renormalize_perturbation(v, u, eps)
            continue

        if n >= transient:
            lyap_sum += np.log(max(delta, 1e-300) / eps)

        u = _renormalize_perturbation(v, u, eps)

    n_eff = max(1, n_iterations - transient)
    lyap = lyap_sum / n_eff
    return (i, j, float(lyap))


def compute_classical_lyapunov_grid(
    *,
    p: float,
    k: float,
    n_iterations: int = 400,
    transient: int = 50,
    theta_points: int = 25,
    phi_points: int = 25,
    theta_range: tuple[float, float] | list[float] = (0.0, float(np.pi)),
    phi_range: tuple[float, float] | list[float] = (float(-np.pi), float(np.pi)),
    eps: float = 1e-8,
    workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute classical Lyapunov grid for given parameters.

    Returns (theta_grid, phi_grid, lyapunov_grid).
    """
    alpha = float(p) * float(np.pi)
    theta = np.linspace(theta_range[0], theta_range[1], int(theta_points))
    phi = np.linspace(phi_range[0], phi_range[1], int(phi_points))
    lyap_grid = np.zeros((int(theta_points), int(phi_points)), dtype=float)

    args: List[Tuple] = [
        (
            i,
            j,
            float(theta[i]),
            float(phi[j]),
            float(alpha),
            float(k),
            int(n_iterations),
            int(transient),
            float(eps),
        )
        for i in range(int(theta_points))
        for j in range(int(phi_points))
    ]
    total = int(theta_points) * int(phi_points)
    n_workers = resolve_workers(workers)

    if n_workers > 1:
        for i, j, val in run_parallel_unordered(
            _process_grid_point,
            args,
            workers=n_workers,
            progress=True,
            desc="Lyapunov points",
        ):
            lyap_grid[i, j] = val
    else:
        for tpl in args:
            i, j, val = _process_grid_point(tpl)
            lyap_grid[i, j] = val

    return theta, phi, lyap_grid


def run_classical_lyapunov_contour(cfg: RunConfig, ctx: RunContext) -> None:
    """Generate contour plot of classical Lyapunov exponent on (theta, phi) grid.

    Parameters (cfg.params):
       - p: float, rotation parameter (alpha = p * pi), default 0.5
       - k: float, kick strength (default 2.5)

      - n_iterations: int, total iterations (default 400)
      - transient: int, steps to discard before accumulation (default 50)
      - resolution: int, grid resolution used if theta_points/phi_points not set
      - theta_range: [min, max] in radians (default [0, pi])
      - phi_range: [min, max] in radians (default [-pi, pi])
      - theta_points: int, grid points in theta
      - phi_points: int, grid points in phi
      - eps: float, initial separation angle in radians (default 1e-8)
      - workers: int or None, parallel workers

    Outputs: results/YYYY-MM-DD/classical_lyapunov_contour/{plots,data,log}
    """
    start = time.time()
    output = UnifiedOutput("classical_lyapunov_contour", Path("results"))

    p = float(cfg.params.get("p", 0.5))
    k = float(cfg.params.get("k", 2.5))
    n_iterations = int(cfg.params.get("n_iterations", 400))
    transient = int(cfg.params.get("transient", 50))
    resolution = int(cfg.params.get("resolution", cfg.n_points))
    eps = float(cfg.params.get("eps", 1e-8))
    workers = cfg.params.get("workers")

    theta_range = cfg.params.get("theta_range", [0.0, float(np.pi)])
    phi_range = cfg.params.get("phi_range", [float(-np.pi), float(np.pi)])
    theta_points = int(cfg.params.get("theta_points", resolution))
    phi_points = int(cfg.params.get("phi_points", resolution))

    theta, phi, lyap_grid = compute_classical_lyapunov_grid(
        p=p,
        k=k,
        n_iterations=n_iterations,
        transient=transient,
        theta_points=theta_points,
        phi_points=phi_points,
        theta_range=theta_range,
        phi_range=phi_range,
        eps=eps,
        workers=workers,
    )

    data_path = output.save_data(
        theta=theta,
        phi=phi,
        lyapunov=lyap_grid,
        p=p,
        alpha=p * np.pi,
        k=k,
        n_iterations=n_iterations,
        transient=transient,
        eps=eps,
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    vmin = float(np.nanmin(lyap_grid))
    vmax = float(np.nanmax(lyap_grid))
    if np.isfinite(vmin) and np.isfinite(vmax) and vmin < vmax:
        pad = 0.05 * (vmax - vmin)
        vmin_p, vmax_p = vmin - pad, vmax + pad
    else:
        vmin_p, vmax_p = None, None

    cs = ax.contourf(
        phi,
        theta,
        lyap_grid,
        levels=25,
        cmap="magma",
        vmin=vmin_p,
        vmax=vmax_p,
        extend="both",
    )
    cbar = fig.colorbar(cs, ax=ax)
    cbar.set_label("Lyapunov exponent λ (per step)", fontsize=11)

    ax.set_xlabel("φ", fontsize=12)
    ax.set_ylabel("θ", fontsize=12)

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0, np.pi)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
    ax.set_yticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_yticklabels(["0", "π/4", "π/2", "3π/4", "π"])

    plt.tight_layout()
    plot_path = output.save_plot(fig)

    runtime = time.time() - start

    params = {
        "p": p,
        "alpha": p * np.pi,
        "k": k,
        "n_iterations": n_iterations,
        "transient": transient,
        "resolution": resolution,
        "theta_points": theta_points,
        "phi_points": phi_points,
        "theta_range": theta_range,
        "phi_range": phi_range,
        "eps": eps,
        "workers": resolve_workers(workers),
        "seed": cfg.seed,
    }

    results = {
        "lyap_min": float(np.min(lyap_grid)),
        "lyap_max": float(np.max(lyap_grid)),
        "lyap_mean": float(np.mean(lyap_grid)),
    }

    output.append_to_log(
        title=f"Classical Lyapunov (p={p}, k={k})",
        parameters=params,
        results=results,
        plot_path=plot_path,
        data_path=data_path,
        runtime=runtime,
    )

    total = theta_points * phi_points
    print("\nCompleted classical Lyapunov contour:")
    print(f"  Grid: {theta_points} x {phi_points} = {total}")
    print(f"  Runtime: {runtime:.2f} s")
    print(f"  Lyapunov min/max: {results['lyap_min']:.4g} / {results['lyap_max']:.4g}")
    print(f"  Plot saved to: {plot_path}")
    print(f"  Data saved to: {data_path}")
