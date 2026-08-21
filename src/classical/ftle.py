"""Finite-Time Lyapunov Exponent (FTLE) for the classical Kicked Top.

Computes FTLE on a (theta, phi) grid using the analytic Jacobian of the
classical map in Cartesian coordinates, projected onto the tangent plane
of the unit sphere.

The classical QKT map is:
  Step 1 (Rotation by alpha = pi*p around y-axis):
    x_r = x cos(a) + z sin(a)
    y_r = y
    z_r = z cos(a) - x sin(a)

  Step 2 (Kick around z-axis by angle kappa * z_r):
    x' = x_r cos(kz_r) - y_r sin(kz_r)
    y' = y_r cos(kz_r) + x_r sin(kz_r)
    z' = z_r

The FTLE is computed by accumulating the tangent-map Jacobian over n_steps
iterations and extracting the largest singular value restricted to the
tangent plane.

Reference: Shadden, Lekien & Marsden, "Definition and properties of
Lagrangian coherent structures from finite-time Lyapunov exponents in
two-dimensional aperiodic flows", Physica D 212 (2005) 271–304.
"""

from __future__ import annotations

from typing import Tuple, List

import numpy as np


__all__ = [
    "ftle_single_point",
    "ftle_grid",
    "classical_map_step",
    "classical_jacobian",
]


def classical_map_step(
    x: float, y: float, z: float, alpha: float, kappa: float
) -> Tuple[float, float, float]:
    """One step of the classical kicked-top map.

    Args:
        x, y, z: Cartesian coordinates on the unit sphere.
        alpha: Rotation angle (= pi * p).
        kappa: Kick strength.

    Returns:
        Evolved (x', y', z') on the unit sphere.
    """
    ca, sa = np.cos(alpha), np.sin(alpha)
    # Rotation around y
    xr = x * ca + z * sa
    yr = y
    zr = z * ca - x * sa

    # Kick around z by angle kappa * zr
    kick = kappa * zr
    ck, sk = np.cos(kick), np.sin(kick)
    xp = xr * ck - yr * sk
    yp = yr * ck + xr * sk
    zp = zr

    return xp, yp, zp


def classical_jacobian(
    x: float, y: float, z: float, alpha: float, kappa: float
) -> np.ndarray:
    """Analytic 3x3 Jacobian of one classical map step.

    Returns d(x', y', z') / d(x, y, z) as a 3x3 matrix.

    The map is F = Kick ∘ Rotation:
      Rotation R_y(alpha): (x,y,z) -> (xr, yr, zr)
      Kick K(kappa):       (xr,yr,zr) -> (x', y', z')

    By chain rule, dF/d(x,y,z) = (dK/d(xr,yr,zr)) @ (dR/d(x,y,z)).
    """
    ca, sa = np.cos(alpha), np.sin(alpha)

    # Rotation Jacobian dR/d(x,y,z) — constant matrix
    #   xr = ca*x + sa*z   -> dxr/dx = ca,  dxr/dy = 0,  dxr/dz = sa
    #   yr = y              -> dyr/dx = 0,   dyr/dy = 1,  dyr/dz = 0
    #   zr = ca*z - sa*x    -> dzr/dx = -sa, dzr/dy = 0,  dzr/dz = ca
    dR = np.array([
        [ca,  0.0, sa],
        [0.0, 1.0, 0.0],
        [-sa, 0.0, ca],
    ], dtype=float)

    # Intermediate rotated state
    xr = ca * x + sa * z
    yr = y
    zr = ca * z - sa * x

    # Kick: phi_k = kappa * zr
    #   x' = xr cos(phi_k) - yr sin(phi_k)
    #   y' = yr cos(phi_k) + xr sin(phi_k)
    #   z' = zr
    phi_k = kappa * zr
    ck, sk = np.cos(phi_k), np.sin(phi_k)

    # Kick Jacobian dK/d(xr, yr, zr):
    #   dx'/dxr = cos(phi_k)
    #   dx'/dyr = -sin(phi_k)
    #   dx'/dzr = -xr sin(phi_k) kappa - yr cos(phi_k) kappa
    #           = -kappa (xr sin(phi_k) + yr cos(phi_k))
    #
    #   dy'/dxr = sin(phi_k)
    #   dy'/dyr = cos(phi_k)
    #   dy'/dzr = yr (-sin(phi_k)) kappa + xr cos(phi_k) kappa
    #           = kappa (xr cos(phi_k) - yr sin(phi_k))
    #
    #   dz'/dxr = 0
    #   dz'/dyr = 0
    #   dz'/dzr = 1
    dK = np.array([
        [ck,  -sk, -kappa * (xr * sk + yr * ck)],
        [sk,   ck,  kappa * (xr * ck - yr * sk)],
        [0.0, 0.0, 1.0],
    ], dtype=float)

    return dK @ dR


def _tangent_projection(v: np.ndarray) -> np.ndarray:
    """Projection matrix onto the tangent plane at unit vector v.

    P = I - v v^T
    """
    v = v / np.linalg.norm(v)
    return np.eye(3) - np.outer(v, v)


def ftle_single_point(
    theta: float,
    phi: float,
    alpha: float,
    kappa: float,
    n_steps: int,
    transient: int = 0,
    project_initial: bool = False,
) -> float:
    """Compute FTLE at a single initial condition on the Bloch sphere.

    Uses tangent-map method: accumulate the Jacobian product over n_steps
    iterations, project onto the tangent plane at the final point, and
    extract the largest singular value.

    Args:
        theta: Polar angle [0, pi].
        phi: Azimuthal angle [-pi, pi].
        alpha: Rotation angle = pi * p.
        kappa: Kick strength.
        n_steps: Number of map iterations (after transient).
        transient: Number of initial iterations to discard.
        project_initial: If True, restrict the accumulated map at both the
            initial and final tangent planes. False retains the submitted
            calculation, which projected only at the final point.

    Returns:
        FTLE value (largest finite-time Lyapunov exponent per step).
    """
    # Initial Cartesian position
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)

    # Skip transient
    for _ in range(transient):
        x, y, z = classical_map_step(x, y, z, alpha, kappa)

    initial_tangent_projection = _tangent_projection(np.array([x, y, z]))

    # Accumulate tangent map
    M = np.eye(3, dtype=float)
    for _ in range(n_steps):
        J = classical_jacobian(x, y, z, alpha, kappa)
        M = J @ M
        x, y, z = classical_map_step(x, y, z, alpha, kappa)
        # Renormalize to stay on sphere (numerical safety)
        r = np.sqrt(x * x + y * y + z * z)
        if r > 0:
            x, y, z = x / r, y / r, z / r

    # Project M onto the tangent plane at the final point
    v_final = np.array([x, y, z])
    P = _tangent_projection(v_final)
    M_tangent = P @ M
    if project_initial:
        M_tangent = M_tangent @ initial_tangent_projection

    # FTLE = (1/n_steps) * ln(largest singular value of M_tangent)
    # We use SVD; the third singular value (normal direction) should be ~0
    sv = np.linalg.svd(M_tangent, compute_uv=False)
    # Take the largest singular value (restricted to tangent plane)
    sigma_max = max(sv[0], 1e-300)

    return float(np.log(sigma_max) / max(n_steps, 1))


def _process_ftle_point(args: tuple) -> Tuple[int, int, float]:
    """Worker function for parallel FTLE computation."""
    i, j, theta, phi, alpha, kappa, n_steps, transient, project_initial = args
    val = ftle_single_point(
        theta,
        phi,
        alpha,
        kappa,
        n_steps,
        transient,
        project_initial=project_initial,
    )
    return (i, j, val)


def ftle_grid(
    *,
    p: float,
    kappa: float,
    n_steps: int = 400,
    transient: int = 50,
    theta_points: int = 31,
    phi_points: int = 31,
    theta_range: Tuple[float, float] = (0.0, float(np.pi)),
    phi_range: Tuple[float, float] = (float(-np.pi), float(np.pi)),
    workers: int | None = None,
    project_initial: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute FTLE on a (theta, phi) grid.

    Args:
        p: Precession parameter (alpha = pi * p).
        kappa: Kick strength.
        n_steps: Number of map iterations for FTLE.
        transient: Transient steps to discard.
        theta_points: Grid resolution in theta.
        phi_points: Grid resolution in phi.
        theta_range: (min, max) for theta.
        phi_range: (min, max) for phi.
        workers: Number of parallel workers (None = auto).
        project_initial: If True, project at the initial and final tangent
            planes. False retains the submitted final-only projection.

    Returns:
        (theta_arr, phi_arr, ftle_grid) where ftle_grid is
        shape (theta_points, phi_points).
    """
    from src.utils.parallel import run_parallel_unordered, resolve_workers

    alpha = float(p) * np.pi
    theta_arr = np.linspace(theta_range[0], theta_range[1], theta_points)
    phi_arr = np.linspace(phi_range[0], phi_range[1], phi_points)
    grid = np.zeros((theta_points, phi_points), dtype=float)

    args = [
        (i, j, float(theta_arr[i]), float(phi_arr[j]),
         float(alpha), float(kappa), int(n_steps), int(transient),
         bool(project_initial))
        for i in range(theta_points)
        for j in range(phi_points)
    ]

    n_workers = resolve_workers(workers)

    if n_workers > 1:
        for i, j, val in run_parallel_unordered(
            _process_ftle_point,
            args,
            workers=n_workers,
            progress=True,
            desc="FTLE grid",
        ):
            grid[i, j] = val
    else:
        for tpl in args:
            i, j, val = _process_ftle_point(tpl)
            grid[i, j] = val

    return theta_arr, phi_arr, grid
