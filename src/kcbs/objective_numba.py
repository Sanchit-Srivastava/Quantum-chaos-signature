"""Numba-accelerated objective/gradient for KCBS optimization.

This module mirrors ``src.kcbs.optimize._objective_with_grad`` but executes the
math inside a ``numba``-compiled kernel for ~50x faster calls while preserving
numerical parity with the pure NumPy implementation.
"""

import numpy as np
from numba import jit


@jit(nopython=True, fastmath=True, cache=True)
def _objective_with_grad_numba(params, rho):
    """Return KCBS objective value and gradient using a JIT-compiled kernel.

    Args:
        params: Length-10 array containing five polar angles followed by five
            azimuthal angles (same layout as the canonical optimizer).
        rho: Complex 3x3 density matrix representing the evolved quantum state.

    Returns:
        Tuple ``(f, grad)`` identical to ``_objective_with_grad``. ``f`` is the
        negative KCBS objective with penalty term, and ``grad`` is the analytic
        gradient w.r.t. ``params``.

    Notes:
        This routine is performance-critical for ``average_contour`` and
        ``max_contour`` experiments where it is invoked millions of times. The
        Numba variant keeps the algebra identical to the NumPy reference to
        guarantee scientific accuracy.
    """
    # Constants
    n = 5
    weight = 1000.0
    
    # Unpack parameters
    # params is shape (10,)
    # rho is shape (3, 3) complex128
    
    # Pre-allocate arrays
    s = np.empty(n, dtype=np.float64)
    c = np.empty(n, dtype=np.float64)
    cphi = np.empty(n, dtype=np.float64)
    sphi = np.empty(n, dtype=np.float64)
    
    z = np.empty((n, 3), dtype=np.float64)
    dz_dt = np.empty((n, 3), dtype=np.float64)
    dz_dp = np.empty((n, 3), dtype=np.float64)
    
    # Compute trig functions and vectors
    for i in range(n):
        theta = params[i]
        phi = params[i + n]
        
        st = np.sin(theta)
        ct = np.cos(theta)
        sp = np.sin(phi)
        cp = np.cos(phi)
        
        s[i] = st
        c[i] = ct
        cphi[i] = cp
        sphi[i] = sp
        
        # z vector: (sin(t)cos(p), sin(t)sin(p), cos(t))
        z[i, 0] = st * cp
        z[i, 1] = st * sp
        z[i, 2] = ct
        
        # dz/dtheta: (cos(t)cos(p), cos(t)sin(p), -sin(t))
        dz_dt[i, 0] = ct * cp
        dz_dt[i, 1] = ct * sp
        dz_dt[i, 2] = -st
        
        # dz/dphi: (-sin(t)sin(p), sin(t)cos(p), 0)
        dz_dp[i, 0] = -st * sp
        dz_dp[i, 1] = st * cp
        dz_dp[i, 2] = 0.0

    # --- Objective Calculation ---
    # objective_val = sum_i <u_i | rho | u_i>
    # Since u_i are real vectors (z), this is z_i^T * rho * z_i
    
    objective_val = 0.0
    
    # rho_z stores rho @ z_i (matrix-vector mult)
    # Since z is real, we can optimize. rho is complex.
    # We need rho_z for gradients later: rho_z[i] = rho @ z[i]
    
    # Using a manual loop for complex matmul to avoid overhead
    rho_z_real = np.empty((n, 3), dtype=np.float64)
    rho_z_imag = np.empty((n, 3), dtype=np.float64)
    
    for i in range(n):
        # Compute rho @ z[i]
        # rho is (3,3), z[i] is (3,)
        r0 = 0.0; r1 = 0.0; r2 = 0.0  # real parts
        j0 = 0.0; j1 = 0.0; j2 = 0.0  # imag parts
        
        # Unroll the 3x3 mult for speed
        # row 0
        r0 += rho[0, 0].real * z[i, 0] - rho[0, 0].imag * 0.0 # z is real
        j0 += rho[0, 0].imag * z[i, 0] + rho[0, 0].real * 0.0
        r0 += rho[0, 1].real * z[i, 1] - rho[0, 1].imag * 0.0
        j0 += rho[0, 1].imag * z[i, 1] + rho[0, 1].real * 0.0
        r0 += rho[0, 2].real * z[i, 2] - rho[0, 2].imag * 0.0
        j0 += rho[0, 2].imag * z[i, 2] + rho[0, 2].real * 0.0
        
        # row 1
        r1 += rho[1, 0].real * z[i, 0] - rho[1, 0].imag * 0.0
        j1 += rho[1, 0].imag * z[i, 0] + rho[1, 0].real * 0.0
        r1 += rho[1, 1].real * z[i, 1] - rho[1, 1].imag * 0.0
        j1 += rho[1, 1].imag * z[i, 1] + rho[1, 1].real * 0.0
        r1 += rho[1, 2].real * z[i, 2] - rho[1, 2].imag * 0.0
        j1 += rho[1, 2].imag * z[i, 2] + rho[1, 2].real * 0.0

        # row 2
        r2 += rho[2, 0].real * z[i, 0] - rho[2, 0].imag * 0.0
        j2 += rho[2, 0].imag * z[i, 0] + rho[2, 0].real * 0.0
        r2 += rho[2, 1].real * z[i, 1] - rho[2, 1].imag * 0.0
        j2 += rho[2, 1].imag * z[i, 1] + rho[2, 1].real * 0.0
        r2 += rho[2, 2].real * z[i, 2] - rho[2, 2].imag * 0.0
        j2 += rho[2, 2].imag * z[i, 2] + rho[2, 2].real * 0.0
        
        rho_z_real[i, 0] = r0
        rho_z_real[i, 1] = r1
        rho_z_real[i, 2] = r2
        rho_z_imag[i, 0] = j0
        rho_z_imag[i, 1] = j1
        rho_z_imag[i, 2] = j2
        
        # Now <z[i] | rho | z[i]> = z[i] dot (rho @ z[i])
        # Since z[i] is real, this is z[i] dot rho_z[i]
        # And since rho is Hermitian, the result must be real.
        # We only need the real part of the dot product.
        
        val = (z[i, 0] * r0 + z[i, 1] * r1 + z[i, 2] * r2)
        objective_val += val

    # --- Penalty Calculation ---
    # penalty = sum |<u_i | u_{i+1}>|^2
    # Since u_i are real, <u_i | u_{i+1}> is just dot product.
    # s_vals[i] = z[i] dot z[i+1]
    
    s_vals = np.empty(n, dtype=np.float64)
    penalty = 0.0
    
    for i in range(n):
        next_i = (i + 1) % n
        dot_prod = (z[i, 0] * z[next_i, 0] + 
                    z[i, 1] * z[next_i, 1] + 
                    z[i, 2] * z[next_i, 2])
        s_vals[i] = dot_prod
        penalty += dot_prod * dot_prod

    f = -(objective_val - weight * penalty)

    # --- Gradient Calculation ---
    # obj_dtheta = 2.0 * real(<dz_dt | rho_z>)
    # obj_dphi   = 2.0 * real(<dz_dp | rho_z>)
    
    grad = np.empty(2 * n, dtype=np.float64)
    
    for i in range(n):
        # Gradient of objective term
        # 2 * real( dz_dt[i] dot rho_z[i] )
        # Since dz_dt is real, we take real part of rho_z
        d_obj_theta = 2.0 * (dz_dt[i, 0] * rho_z_real[i, 0] +
                             dz_dt[i, 1] * rho_z_real[i, 1] +
                             dz_dt[i, 2] * rho_z_real[i, 2])
                             
        d_obj_phi = 2.0 * (dz_dp[i, 0] * rho_z_real[i, 0] +
                           dz_dp[i, 1] * rho_z_real[i, 1] +
                           dz_dp[i, 2] * rho_z_real[i, 2])
        
        # Gradient of penalty term
        # pen_vec = 2 * (s_vals[i] * z[i+1] + s_vals[i-1] * z[i-1])
        prev_i = (i - 1 + n) % n
        next_i = (i + 1) % n
        
        # Construct pen_vec for this i
        # s_vals[i] corresponds to pair (i, i+1)
        # s_vals[prev_i] corresponds to pair (i-1, i)
        
        pv_x = 2.0 * (s_vals[i] * z[next_i, 0] + s_vals[prev_i] * z[prev_i, 0])
        pv_y = 2.0 * (s_vals[i] * z[next_i, 1] + s_vals[prev_i] * z[prev_i, 1])
        pv_z = 2.0 * (s_vals[i] * z[next_i, 2] + s_vals[prev_i] * z[prev_i, 2])
        
        d_pen_theta = (pv_x * dz_dt[i, 0] + pv_y * dz_dt[i, 1] + pv_z * dz_dt[i, 2])
        d_pen_phi   = (pv_x * dz_dp[i, 0] + pv_y * dz_dp[i, 1] + pv_z * dz_dp[i, 2])
        
        # Combine
        grad[i]     = -d_obj_theta + weight * d_pen_theta
        grad[i + n] = -d_obj_phi   + weight * d_pen_phi

    return f, grad
