"""
KCBS optimization orchestration (canonical multi-start gradient optimizer).

This module implements the canonical KCBS optimizer using an analytic
gradient (vectorized) with L-BFGS-B and returns a structured KCBSResult.

This is the primary entry point for computing KCBS violations.
"""

from __future__ import annotations

import time
from typing import Callable, Optional
import importlib
import importlib.util

import numpy as np
from scipy.optimize import minimize
import warnings

from .objective import kcbs_objective  # retained for potential comparisons
from .result import KCBSResult

ObjectiveFn = Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]]

# Try to import Numba-optimized objective.  The import itself is optional; we
# automatically fall back to the pure NumPy implementation whenever numba is not
# installed (e.g., constrained CI images or minimal environments).
_spec = importlib.util.find_spec("src.kcbs.objective_numba")
if _spec is not None:  # pragma: no branch - straight availability probe
    _objective_numba_module = importlib.import_module("src.kcbs.objective_numba")
    _objective_with_grad_numba = getattr(
        _objective_numba_module, "_objective_with_grad_numba", None
    )
    _HAS_NUMBA = _objective_with_grad_numba is not None
else:  # pragma: no cover - exercised when numba missing
    _objective_with_grad_numba = None
    _HAS_NUMBA = False


# ---------------------------------------------------------------------------


# Internal analytic objective + gradient (vectorized)
# ---------------------------------------------------------------------------


def _objective_with_grad(
    params: np.ndarray, rho: np.ndarray
) -> tuple[float, np.ndarray]:
    """Return (f, grad) for KCBS objective with penalty.

    The objective matches the canonical scalar objective in ``kcbs_objective``
    (negative sign convention for minimization) but is re-derived here with an
    analytic gradient for faster convergence under L-BFGS-B.
    """
    n = 5
    thetas = params[:n]
    phis = params[n:]

    s = np.sin(thetas)
    c = np.cos(thetas)
    cphi = np.cos(phis)
    sphi = np.sin(phis)

    z = np.column_stack((s * cphi, s * sphi, c))  # (n,3)
    dz_dt = np.column_stack((c * cphi, c * sphi, -s))  # (n,3)
    dz_dp = np.column_stack((-s * sphi, s * cphi, np.zeros_like(s)))  # (n,3)

    rho_z = (rho @ z.T).T  # (n,3)
    objective_val = float(np.real(np.einsum("ij,ij->", z, rho_z)))

    z_ip1 = np.roll(z, -1, axis=0)
    s_vals = np.einsum("ij,ij->i", z, z_ip1)
    penalty = float(np.sum(np.abs(s_vals) ** 2))

    weight = 1000.0
    f = -(objective_val - weight * penalty)

    # Gradient
    obj_dtheta = 2.0 * np.real(np.einsum("ij,ij->i", dz_dt, rho_z))
    obj_dphi = 2.0 * np.real(np.einsum("ij,ij->i", dz_dp, rho_z))

    s_im1 = np.roll(s_vals, 1)
    z_im1 = np.roll(z, 1, axis=0)
    pen_vec = 2.0 * (s_vals[:, None] * z_ip1 + s_im1[:, None] * z_im1)
    pen_dtheta = np.real(np.einsum("ij,ij->i", pen_vec, dz_dt))
    pen_dphi = np.real(np.einsum("ij,ij->i", pen_vec, dz_dp))

    grad_theta = -obj_dtheta + weight * pen_dtheta
    grad_phi = -obj_dphi + weight * pen_dphi
    grad = np.concatenate([grad_theta, grad_phi]).astype(float, copy=False)
    return f, grad


# ---------------------------------------------------------------------------
# Multi-start optimization returning KCBSResult
# ---------------------------------------------------------------------------


def kcbs_violation_result(
    rho: np.ndarray,
    n_trials: int = 3,
    x0: Optional[np.ndarray] = None,
    profile: bool = True,
    use_gradient: bool = True,
    seed: Optional[int] = None,
) -> KCBSResult:
    """Compute KCBS contextuality violation returning a structured result.

    Parameters
    ----------
    rho : np.ndarray
        Density matrix (3x3 spin-1).
    n_trials : int, default 3
        Number of multi-start trials (different random initializations unless ``x0`` provided).
    x0 : np.ndarray, optional
        Optional fixed starting point (length 10). If provided the same starting
        vector is reused for all trials.
    profile : bool, default True
        If True, collect wall-time per trial and overall elapsed time.
    use_gradient : bool, default True
        Whether to use analytic gradient. If False, falls back to scalar objective.
    seed : int, optional
        If provided and ``x0`` is None, use a local RNG seeded with ``seed`` for
        trial initializations. This makes multi-start deterministic and safe under
        multiprocessing (each process gets identical starts for identical inputs).

    Returns
    -------
    KCBSResult
        Structured optimization outcome; iterable yielding (value, params).
    """
    if n_trials <= 0:
        return KCBSResult(
            None,
            None,
            int(n_trials),
            0,
            "fail",
            message="0 trials requested",
            n_fail=0,
            errors=(),
            best_trial=None,
        )

    best_violation: Optional[float] = None
    best_params: Optional[np.ndarray] = None
    best_trial: Optional[int] = None
    success_count = 0
    fail_count = 0
    error_msgs: list[str] = []

    total_evals = 0
    start_time = time.perf_counter() if profile else None

    trial_evals: list[int] = []
    trial_success: list[bool] = []
    trial_starts: list[np.ndarray] = []
    trial_times: list[float | None] = []

    bounds = [(0, np.pi)] * 5 + [(0, 2 * np.pi)] * 5

    # Optional local RNG for deterministic multi-start.
    # Falls back to global np.random when seed is not provided.
    local_rng = None
    if seed is not None:
        local_rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)

    # Select objective function
    if use_gradient and _HAS_NUMBA and _objective_with_grad_numba is not None:
        # Use Numba optimized version
        objective_fn = _objective_with_grad_numba
    else:
        # Use standard NumPy version
        objective_fn = _objective_with_grad

    def _objective_adapter(x, r):
        return objective_fn(x, r)

    for trial_index in range(n_trials):
        if x0 is None:
            if local_rng is None:
                theta_init = np.random.uniform(0, np.pi, 5)
                phi_init = np.random.uniform(0, 2 * np.pi, 5)
            else:
                theta_init = local_rng.uniform(0, np.pi, 5)
                phi_init = local_rng.uniform(0, 2 * np.pi, 5)
            initial_params = np.concatenate([theta_init, phi_init])
        else:
            initial_params = np.asarray(x0, dtype=float)
        trial_starts.append(initial_params.astype(float, copy=True))
        t0 = time.perf_counter() if profile else None
        try:
            if use_gradient:
                result = minimize(
                    _objective_adapter,
                    initial_params,
                    args=(rho,),
                    method="L-BFGS-B",
                    bounds=bounds,
                    jac=True,
                    options={"maxiter": 500, "ftol": 1e-6},
                )

            else:  # Fallback pure scalar objective (slower)
                result = minimize(
                    kcbs_objective,
                    initial_params,
                    args=(rho,),
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 1000, "ftol": 1e-9},
                )
            nfev_val = None
            if hasattr(result, "nfev"):
                try:
                    nfev_val = int(result.nfev)
                    total_evals += nfev_val
                except Exception:
                    nfev_val = None
            trial_evals.append(nfev_val if nfev_val is not None else 0)
            if result.success:
                trial_success.append(True)
                success_count += 1
                violation = -float(result.fun)
                if best_violation is None or violation > best_violation:
                    best_violation = float(violation)
                    best_params = result.x.astype(float, copy=True)
                    best_trial = trial_index
            else:
                trial_success.append(False)
                fail_count += 1
                if result.message and len(error_msgs) < 3:
                    error_msgs.append(str(result.message))
        except Exception as exc:  # pragma: no cover
            trial_evals.append(0)
            trial_success.append(False)
            fail_count += 1
            if len(error_msgs) < 3:
                error_msgs.append(f"exc:{type(exc).__name__}:{exc}")
        finally:
            if profile and t0 is not None:
                trial_times.append(time.perf_counter() - t0)
            else:
                trial_times.append(None)

    status = "ok" if success_count > 0 and best_violation is not None else "fail"
    if profile and start_time is not None:
        elapsed = time.perf_counter() - start_time
    else:
        elapsed = None
    avg_evals = (
        (total_evals / success_count) if (success_count and total_evals) else None
    )

    if status == "ok":
        parts = [
            f"kcbs_violation_result: {success_count}/{n_trials} successes",
            f"best={best_violation:.6f}" if best_violation is not None else "best=None",
            f"fails={fail_count}",
            "grad=1" if use_gradient else "grad=0",
        ]
        if elapsed is not None:
            parts.append(f"time={elapsed:.4f}s")
        if total_evals:
            parts.append(f"evals={total_evals}")
        if avg_evals:
            parts.append(f"avg_evals_per_success={avg_evals:.1f}")
        msg = "; ".join(parts)
    else:
        base = f"kcbs_violation_result: 0/{n_trials} successes"
        if error_msgs:
            em = "; ".join(error_msgs)
            if len(error_msgs) == 3 and fail_count > 3:
                em += " ..."
            msg = f"{base}; errors={em}"
        else:
            msg = f"{base}; no optimizer success"

    return KCBSResult(
        best_violation,
        best_params,
        n_trials,
        success_count,
        status,
        msg,
        n_fail=fail_count,
        errors=tuple(error_msgs),
        best_trial=best_trial,
        total_time=elapsed,
        total_evals=total_evals if total_evals else None,
        evals_per_success=avg_evals,
        trial_evals=tuple(trial_evals),
        trial_success=tuple(trial_success),
        trial_starts=tuple(trial_starts),
        trial_times=tuple(trial_times),
    )


# Public facade ----------------------------------------------------------------


def kcbs_violation(
    rho: np.ndarray,
    n_trials: int = 3,
    x0: Optional[np.ndarray] = None,
    profile: bool = True,
    seed: Optional[int] = None,
) -> KCBSResult:
    """Compute KCBS contextuality violation (canonical analytic-gradient path).

    If ``seed`` is provided and ``x0`` is not, multi-start initializations are
    generated from a local RNG seeded with ``seed`` to make the result
    reproducible (and safe under multiprocessing).

    Returns
    -------
    KCBSResult
        Structured result. Supports tuple unpacking ``value, params``.
    """
    return kcbs_violation_result(
        rho,
        n_trials=n_trials,
        x0=x0,
        profile=profile,
        use_gradient=True,
        seed=seed,
    )


# Alias for discoverability (optional user preference)


def kcbs_optimize(
    rho: np.ndarray,
    n_trials: int = 3,
    x0: Optional[np.ndarray] = None,
    profile: bool = True,
    seed: Optional[int] = None,
) -> KCBSResult:
    return kcbs_violation(rho, n_trials=n_trials, x0=x0, profile=profile, seed=seed)


# Backwards placeholder retained; now identical to kcbs_violation


def kcbs_violation_with_grad(
    rho: np.ndarray, n_trials: int = 3, x0: Optional[np.ndarray] = None
) -> KCBSResult:  # kept for legacy imports
    return kcbs_violation(rho, n_trials=n_trials, x0=x0)
