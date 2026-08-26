"""
KCBS optimization orchestration (canonical multi-start gradient optimizer).

This module implements the canonical KCBS optimizer using an analytic
gradient (vectorized) with L-BFGS-B and returns a structured KCBSResult.

This is the primary entry point for computing KCBS violations.
"""

from __future__ import annotations

import importlib
import time
from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize

from .objective import kcbs_objective  # retained for potential comparisons
from .result import KCBSResult

ObjectiveFn = Callable[[np.ndarray, np.ndarray], tuple[float, np.ndarray]]
_PENALTY_WEIGHT = 1000.0


def _load_numba_objective() -> Optional[ObjectiveFn]:
    """Load the optional Numba objective, returning ``None`` if unavailable."""
    try:
        module = importlib.import_module(".objective_numba", package=__package__)
    except ModuleNotFoundError as exc:
        if exc.name != "numba":
            raise
        return None
    return getattr(module, "_objective_with_grad_numba", None)


_objective_with_grad_numba = _load_numba_objective()
_HAS_NUMBA = _objective_with_grad_numba is not None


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

    f = -(objective_val - _PENALTY_WEIGHT * penalty)

    # Gradient
    obj_dtheta = 2.0 * np.real(np.einsum("ij,ij->i", dz_dt, rho_z))
    obj_dphi = 2.0 * np.real(np.einsum("ij,ij->i", dz_dp, rho_z))

    s_im1 = np.roll(s_vals, 1)
    z_im1 = np.roll(z, 1, axis=0)
    pen_vec = 2.0 * (s_vals[:, None] * z_ip1 + s_im1[:, None] * z_im1)
    pen_dtheta = np.real(np.einsum("ij,ij->i", pen_vec, dz_dt))
    pen_dphi = np.real(np.einsum("ij,ij->i", pen_vec, dz_dp))

    grad_theta = -obj_dtheta + _PENALTY_WEIGHT * pen_dtheta
    grad_phi = -obj_dphi + _PENALTY_WEIGHT * pen_dphi
    grad = np.concatenate([grad_theta, grad_phi]).astype(float, copy=False)
    return f, grad


def _result_value_diagnostics(
    params: np.ndarray, rho: np.ndarray
) -> tuple[float, float, float, float]:
    """Return raw KCBS value and orthogonality penalty diagnostics."""
    n = 5
    thetas = np.asarray(params[:n], dtype=float)
    phis = np.asarray(params[n:], dtype=float)
    directions = np.column_stack(
        (
            np.sin(thetas) * np.cos(phis),
            np.sin(thetas) * np.sin(phis),
            np.cos(thetas),
        )
    )
    rho_directions = (rho @ directions.T).T
    raw_value = float(
        np.real(np.einsum("ij,ij->", directions, rho_directions))
    )
    adjacent_overlaps = np.einsum(
        "ij,ij->i", directions, np.roll(directions, -1, axis=0)
    )
    orthogonality_residual = float(np.sum(np.abs(adjacent_overlaps) ** 2))
    penalty = float(_PENALTY_WEIGHT * orthogonality_residual)
    max_adjacent_overlap = float(np.max(np.abs(adjacent_overlaps)))
    return raw_value, orthogonality_residual, penalty, max_adjacent_overlap


def _optional_int(value: object) -> int | None:
    """Convert an optional optimizer diagnostic to an integer."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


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
    ftol: float = 1e-6,
) -> KCBSResult:
    """Compute KCBS contextuality violation returning a structured result.

    Parameters
    ----------
    rho : np.ndarray
        Density matrix (3x3 spin-1).
    n_trials : int, default 3
        Number of multi-start trials. If ``x0`` is supplied, it replaces only
        the first random initialization.
    x0 : np.ndarray, optional
        Optional warm starting point (length 10). It is used for the first trial;
        any remaining trials use fresh random starts.
    profile : bool, default True
        If True, collect wall-time per trial and overall elapsed time.
    use_gradient : bool, default True
        Whether to use analytic gradient. (Future: fallback to scalar objective only.)
    seed : int, optional
        If provided, use a local RNG seeded with ``seed`` for random trial
        initializations, including trials after an optional warm start. This makes
        multi-start deterministic and safe under multiprocessing.
    ftol : float, default 1e-6
        Positive convergence tolerance passed to L-BFGS-B for every trial.

    Returns
    -------
    KCBSResult
        Structured optimization outcome; iterable yielding (value, params).
    """
    try:
        ftol_value = float(ftol)
    except (TypeError, ValueError) as exc:
        raise ValueError("ftol must be a positive finite number") from exc
    if not np.isfinite(ftol_value) or ftol_value <= 0:
        raise ValueError("ftol must be a positive finite number")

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
    best_raw_value: Optional[float] = None
    best_orthogonality_residual: Optional[float] = None
    best_penalty: Optional[float] = None
    best_max_adjacent_overlap: Optional[float] = None
    best_optimizer_status: Optional[int] = None
    best_optimizer_message = ""
    best_optimizer_nit: Optional[int] = None
    best_optimizer_nfev: Optional[int] = None
    best_optimizer_njev: Optional[int] = None
    success_count = 0
    fail_count = 0
    error_msgs: list[str] = []

    total_evals = 0
    start_time = time.perf_counter() if profile else None

    trial_evals: list[int] = []
    trial_success: list[bool] = []
    trial_starts: list[np.ndarray] = []
    trial_times: list[float | None] = []
    trial_terminal_params: list[np.ndarray | None] = []

    bounds = [(0, np.pi)] * 5 + [(0, 2 * np.pi)] * 5

    # Optional local RNG for deterministic multi-start.
    # Keep legacy behavior (global np.random) when seed is not provided.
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
        if x0 is not None and trial_index == 0:
            initial_params = np.asarray(x0, dtype=float).copy()
        else:
            if local_rng is None:
                theta_init = np.random.uniform(0, np.pi, 5)
                phi_init = np.random.uniform(0, 2 * np.pi, 5)
            else:
                theta_init = local_rng.uniform(0, np.pi, 5)
                phi_init = local_rng.uniform(0, 2 * np.pi, 5)
            initial_params = np.concatenate([theta_init, phi_init])
        trial_starts.append(initial_params.astype(float, copy=True))
        t0 = time.perf_counter() if profile else None
        trial_eval = 0
        trial_succeeded = False
        terminal_params = None
        failure_message = ""
        try:
            if use_gradient:
                result = minimize(
                    _objective_adapter,
                    initial_params,
                    args=(rho,),
                    method="L-BFGS-B",
                    bounds=bounds,
                    jac=True,
                    options={"maxiter": 500, "ftol": ftol_value},
                )

            else:  # Fallback pure scalar objective (slower)
                result = minimize(
                    kcbs_objective,
                    initial_params,
                    args=(rho,),
                    method="L-BFGS-B",
                    bounds=bounds,
                    options={"maxiter": 1000, "ftol": ftol_value},
                )
            try:
                terminal = np.asarray(getattr(result, "x", None), dtype=float)
                if terminal.shape == (10,) and np.all(np.isfinite(terminal)):
                    terminal_params = terminal.copy()
            except (TypeError, ValueError):
                pass

            try:
                nfev_value = getattr(result, "nfev", None)
                if nfev_value is not None:
                    trial_eval = int(nfev_value)
            except (TypeError, ValueError):
                trial_eval = 0

            if bool(result.success):
                if terminal_params is None:
                    raise ValueError(
                        "successful optimizer result has no finite length-10 endpoint"
                    )
                violation = -float(result.fun)
                candidate_diagnostics = _result_value_diagnostics(
                    terminal_params, rho
                )
                candidate_status = _optional_int(
                    getattr(result, "status", None)
                )
                candidate_message = str(getattr(result, "message", ""))
                candidate_nit = _optional_int(getattr(result, "nit", None))
                candidate_nfev = _optional_int(getattr(result, "nfev", None))
                candidate_njev = _optional_int(getattr(result, "njev", None))
                trial_succeeded = True
                if best_violation is None or violation > best_violation:
                    best_violation = float(violation)
                    best_params = terminal_params.copy()
                    best_trial = trial_index
                    (
                        best_raw_value,
                        best_orthogonality_residual,
                        best_penalty,
                        best_max_adjacent_overlap,
                    ) = candidate_diagnostics
                    best_optimizer_status = candidate_status
                    best_optimizer_message = candidate_message
                    best_optimizer_nit = candidate_nit
                    best_optimizer_nfev = candidate_nfev
                    best_optimizer_njev = candidate_njev
            else:
                try:
                    failure_message = str(getattr(result, "message", ""))
                except Exception as exc:
                    failure_message = f"exc:{type(exc).__name__}:{exc}"
        except Exception as exc:
            trial_succeeded = False
            failure_message = f"exc:{type(exc).__name__}:{exc}"
        finally:
            trial_evals.append(trial_eval)
            trial_success.append(trial_succeeded)
            trial_terminal_params.append(terminal_params)
            total_evals += trial_eval
            if trial_succeeded:
                success_count += 1
            else:
                fail_count += 1
                if failure_message and len(error_msgs) < 3:
                    error_msgs.append(failure_message)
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
        raw_value=best_raw_value,
        orthogonality_residual=best_orthogonality_residual,
        penalty=best_penalty,
        penalty_weight=_PENALTY_WEIGHT,
        max_adjacent_overlap=best_max_adjacent_overlap,
        optimizer_status=best_optimizer_status,
        optimizer_message=best_optimizer_message,
        optimizer_nit=best_optimizer_nit,
        optimizer_nfev=best_optimizer_nfev,
        optimizer_njev=best_optimizer_njev,
        trial_terminal_params=tuple(trial_terminal_params),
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

    If ``seed`` is provided, random multi-start initializations are generated
    from a local RNG seeded with ``seed``. When ``x0`` is supplied, it is used
    once and the remaining starts are random.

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
