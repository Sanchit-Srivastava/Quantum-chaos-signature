"""Control Floquet unitaries for the chaos-vs-nonlinearity comparison.

These unitaries serve as negative controls: they share structural features
with the QKT Floquet step (nonlinear kick, same Hilbert space dimension)
but lack the non-commuting precession that generates classical chaos.

If the contextuality diagnostics (K_hybrid, violation fraction) track
*classical chaos* rather than merely *nonlinear unitary deformation*,
they should produce qualitatively different phase-space structure under
these controls compared to the full QKT.

Three controls are provided:

1. **Twist-only** (``U_twist_only``):
   ``U = exp(-i kappa J_z^2 / 2)``
   The nonlinear kick with no precession.  Classical limit: deterministic
   z-twist, no mixing, no chaotic sea.

2. **Commuting twist+rotation** (``U_commuting``):
   ``U = exp(-i kappa J_z^2 / 2) exp(-i p J_z)``
   Both factors are diagonal in the J_z basis.  Classical limit: trivially
   integrable (no cross-coupling between angular variables).

3. **Spectrum-matched random unitary** (``U_random_matched``):
   Same eigenvalues as the real ``U_qkt(p, k)``, but eigenvectors replaced
   by a Haar-random basis.  Destroys the connection between unitary
   structure and classical phase-space geometry while preserving spectral
   properties.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm as _expm

from ..core.operators.spin import spin


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _get_Jz2() -> np.ndarray:
    """Return J_z^2 for spin-1 (3x3 diagonal matrix)."""
    Sz = spin(0.0, 0.0)  # J_z in Dicke basis
    return Sz @ Sz


def _get_kick(k: float) -> np.ndarray:
    """Return the nonlinear kick unitary exp(-i kappa J_z^2 / 2)."""
    Jz2 = _get_Jz2()
    return _expm(-1j * 0.5 * float(k) * Jz2)


# ---------------------------------------------------------------------------
# Control 1: Twist-only
# ---------------------------------------------------------------------------

def U_twist_only(k: float, n: int) -> np.ndarray:
    """Twist-only Floquet step: U = exp(-i kappa J_z^2 / 2).

    No precession.  The classical limit is a deterministic z-twist
    with no mixing across the sphere.

    Parameters
    ----------
    k : float
        Kick (twist) strength kappa.
    n : int
        Number of Floquet steps.  Returns U^n.

    Returns
    -------
    np.ndarray
        (3, 3) complex unitary matrix.
    """
    U_once = _get_kick(k)
    return np.linalg.matrix_power(U_once, n)


# ---------------------------------------------------------------------------
# Control 2: Commuting twist + J_z rotation
# ---------------------------------------------------------------------------

def U_commuting(p: float, k: float, n: int) -> np.ndarray:
    """Commuting twist + rotation: U = exp(-i kappa J_z^2/2) exp(-i p pi J_z).

    Both factors are diagonal in the J_z eigenbasis, so they commute.
    The classical limit is trivially integrable -- no cross-coupling
    between angular variables, hence no chaos.

    Parameters
    ----------
    p : float
        Precession parameter (rotation angle = p * pi, same convention as QKT).
    k : float
        Kick strength kappa.
    n : int
        Number of Floquet steps.  Returns U^n.

    Returns
    -------
    np.ndarray
        (3, 3) complex unitary matrix.
    """
    Jz = spin(0.0, 0.0)
    U_rot_z = _expm(-1j * np.pi * float(p) * Jz)
    U_kick = _get_kick(k)
    U_once = U_kick @ U_rot_z
    return np.linalg.matrix_power(U_once, n)


# ---------------------------------------------------------------------------
# Control 3: Spectrum-matched random unitary
# ---------------------------------------------------------------------------

def U_random_matched(
    p: float,
    k: float,
    n: int,
    seed: int = 0,
) -> np.ndarray:
    """Spectrum-matched random unitary control.

    Takes the eigenvalues of the real QKT Floquet unitary U_qkt(p, k, 1)
    and replaces the eigenvectors with a Haar-random unitary basis,
    drawn from the seed.

    This destroys the connection between unitary structure and the
    classical phase-space geometry while preserving spectral properties
    (and therefore any signature that depends only on the spectrum).

    Parameters
    ----------
    p : float
        QKT precession parameter (used to match the spectrum).
    k : float
        QKT kick strength kappa (used to match the spectrum).
    n : int
        Number of Floquet steps.  Returns U^n.
    seed : int
        Random seed for the Haar-random basis.

    Returns
    -------
    np.ndarray
        (3, 3) complex unitary matrix.
    """
    from ..systems.qkt.unitary import U_qkt

    U_real = U_qkt(p, k, 1)

    # Eigendecompose to get eigenvalues (phases)
    eigenvalues, _ = np.linalg.eig(U_real)

    # Draw a Haar-random unitary basis
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(Z)
    # Fix the Haar measure: multiply columns by sign of diagonal of R
    d = np.diag(R)
    ph = d / np.abs(d)
    Q = Q @ np.diag(ph)

    # Construct the spectrum-matched unitary: V diag(eigenvalues) V^dag
    U_once = Q @ np.diag(eigenvalues) @ Q.conj().T
    return np.linalg.matrix_power(U_once, n)
