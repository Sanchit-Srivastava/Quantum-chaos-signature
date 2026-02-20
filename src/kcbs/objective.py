"""
KCBS objective function for contextuality optimization.

This module provides the core objective function for computing KCBS
(Klyachko-Can-Binicioglu-Shumovsky) contextuality violations.
"""

import numpy as np
from ..core.operators.spin import spin
from ..core.states.basis import dicke_basis, rotated_basis

try:  # pragma: no cover - import branch
    import numba  # type: ignore

    _NUMBA_AVAILABLE = True
except Exception:  # pragma: no cover - absence path
    _NUMBA_AVAILABLE = False

if _NUMBA_AVAILABLE:

    @numba.njit(fastmath=True, cache=True)  # type: ignore[misc]
    def _kcbs_objective_kernel(
        params: np.ndarray, rho: np.ndarray
    ) -> float:  # pragma: no cover - exercised indirectly
        n = 5
        objective = 0.0
        penalty_acc = 0.0
        two_pi = 2.0 * np.pi
        c_th = np.empty(n)
        s_th = np.empty(n)
        c_ph = np.empty(n)
        s_ph = np.empty(n)
        for i in range(n):
            th = params[i]
            ph = params[i + n] % two_pi
            c_th[i] = np.cos(th)
            s_th[i] = np.sin(th)
            c_ph[i] = np.cos(ph)
            s_ph[i] = np.sin(ph)
        for i in range(n):
            z0 = s_th[i] * c_ph[i]
            z1 = s_th[i] * s_ph[i]
            z2 = c_th[i]
            temp0 = rho[0, 0] * z0 + rho[0, 1] * z1 + rho[0, 2] * z2
            temp1 = rho[1, 0] * z0 + rho[1, 1] * z1 + rho[1, 2] * z2
            temp2 = rho[2, 0] * z0 + rho[2, 1] * z1 + rho[2, 2] * z2
            exp_val = z0 * temp0 + z1 * temp1 + z2 * temp2
            objective += exp_val
            j = (i + 1) % n
            nz0 = s_th[j] * c_ph[j]
            nz1 = s_th[j] * s_ph[j]
            nz2 = c_th[j]
            ov = z0 * nz0 + z1 * nz1 + z2 * nz2
            penalty_acc += ov * ov
        return -1.0 * (objective - penalty_acc * 1000.0)
else:
    _kcbs_objective_kernel = None  # type: ignore


def kcbs_objective(params: np.ndarray, rho: np.ndarray) -> float:
    """Compute KCBS objective (negative; includes orthogonality penalty).

    Parameters
    ----------
    params : np.ndarray
        Parameter vector of length 10: first 5 theta, next 5 phi.
    rho : np.ndarray
        Density matrix (3, 3).

    Returns
    -------
    float
        Negative objective value for minimization.
    """
    if (
        _NUMBA_AVAILABLE
        and _kcbs_objective_kernel is not None
        and params.shape[0] == 10
        and rho.shape == (3, 3)
    ):  # type: ignore[truthy-bool]
        return _kcbs_objective_kernel(
            params, rho
        )  # pragma: no cover (tested via outer call)
    n = 5
    thetas = params[:n]
    phis = params[n:]
    c_th = np.cos(thetas)
    s_th = np.sin(thetas)
    two_pi = 2.0 * np.pi
    phis_n = phis % two_pi
    c_ph = np.cos(phis_n)
    s_ph = np.sin(phis_n)
    z0 = s_th * c_ph
    z1 = s_th * s_ph
    z2 = c_th
    objective = 0.0
    penalty_acc = 0.0
    for i in range(n):
        dz0 = z0[i]
        dz1 = z1[i]
        dz2 = z2[i]
        temp0 = rho[0, 0] * dz0 + rho[0, 1] * dz1 + rho[0, 2] * dz2
        temp1 = rho[1, 0] * dz0 + rho[1, 1] * dz1 + rho[1, 2] * dz2
        temp2 = rho[2, 0] * dz0 + rho[2, 1] * dz1 + rho[2, 2] * dz2
        exp_val = dz0 * temp0 + dz1 * temp1 + dz2 * temp2
        objective += exp_val
        j = (i + 1) % n
        ov = dz0 * z0[j] + dz1 * z1[j] + dz2 * z2[j]
        penalty_acc += ov * ov
    return -1.0 * (objective - penalty_acc * 1000.0)


def kcbs_value_from_params(rho: np.ndarray, params: np.ndarray) -> float:
    """Evaluate KCBS sum for fixed measurement parameters.

    This returns the raw contextuality sum ∑_i ⟨z_i|ρ|z_i⟩ for the five
    projectors defined by the angle vector ``params`` (first 5 theta, next 5 phi).
    No penalty is applied and the value is not negated.

    Parameters
    ----------
    rho : np.ndarray
        Density matrix (3, 3).
    params : np.ndarray
        Parameter vector of length 10.

    Returns
    -------
    float
        KCBS sum for the provided parameters.
    """
    n = 5
    thetas = params[:n]
    phis = params[n:]
    c_th = np.cos(thetas)
    s_th = np.sin(thetas)
    two_pi = 2.0 * np.pi
    phis_n = phis % two_pi
    c_ph = np.cos(phis_n)
    s_ph = np.sin(phis_n)
    z0 = s_th * c_ph
    z1 = s_th * s_ph
    z2 = c_th
    total = 0.0
    for i in range(n):
        dz0 = z0[i]
        dz1 = z1[i]
        dz2 = z2[i]
        temp0 = rho[0, 0] * dz0 + rho[0, 1] * dz1 + rho[0, 2] * dz2
        temp1 = rho[1, 0] * dz0 + rho[1, 1] * dz1 + rho[1, 2] * dz2
        temp2 = rho[2, 0] * dz0 + rho[2, 1] * dz1 + rho[2, 2] * dz2
        exp_val = dz0 * temp0 + dz1 * temp1 + dz2 * temp2
        total += exp_val
    return float(np.real(total))
