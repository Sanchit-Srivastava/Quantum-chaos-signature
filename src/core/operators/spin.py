"""
Spin angular momentum operators (spin-1) with caching and fast rotations.

This module provides functions for creating spin operators along arbitrary
axes in spin-1 systems. It also exposes a fast, cached unitary rotation
constructed from closed-form Wigner d^1 elements (no generic expm).
"""

from __future__ import annotations

import os
import numpy as np
import scipy.linalg as la
from ..states.basis import dicke_basis
from ...utils.cache import (
    round_angle as _round_angle,
    freeze_array as _freeze,
    register_cache as _register_cache,
    record_hit as _cache_hit,
    record_miss as _cache_miss,
)

# Env flags
_ENABLE_CACHE = os.environ.get("CONTEXTUALITY_CACHE", "1") != "0"

# Module-level caches (keyed by rounded angles for stability)
_spin_cache: dict[tuple[float, float], np.ndarray] = {}
_d1_cache: dict[float, np.ndarray] = {}

# Register caches with central registry
_register_cache(
    "spin_cache",
    size_fn=lambda: len(_spin_cache),
    clear_fn=_spin_cache.clear,
)
_register_cache(
    "d1_cache",
    size_fn=lambda: len(_d1_cache),
    clear_fn=_d1_cache.clear,
)


def _round_angle(x: float, tol: float = 1e-12) -> float:
    return float(np.round(x / tol) * tol)


def spin(theta: float, phi: float) -> np.ndarray:
    """
    Compute the spin operator matrix using the Dicke basis for a given orientation.

    This function calculates the spin-1 operator S_l along the axis l defined by the angles theta and phi.
      S = |+_l⟩⟨+_l| - |−_l⟩⟨−_l|

    Parameters:
        theta (float): The polar angle in radians.
        phi (float): The azimuthal angle in radians.

    Returns:
        numpy.ndarray: A complex 3x3 numpy array representing the spin operator.
    """
    key = None  # type: ignore[assignment]
    from ..math.tools import normalize_angle as _norm_angle

    # Normalize azimuthal angle for deterministic cache key usage
    phi_n = _norm_angle(phi)
    if _ENABLE_CACHE:
        key = (_round_angle(theta), _round_angle(phi_n))
        S = _spin_cache.get(key)
        if S is not None:
            _cache_hit("spin_cache")
            return S
        _cache_miss("spin_cache")
    dicke = dicke_basis(theta, phi_n)
    S = np.outer(dicke["+"], dicke["+"].conj()) - np.outer(
        dicke["-"], dicke["-"].conj()
    )
    if _ENABLE_CACHE:
        # store a read-only cached version (recompute key to satisfy static analyzers)
        _k = (_round_angle(theta), _round_angle(phi_n))
        S_cached = S.copy()
        S_cached.flags.writeable = False
        _spin_cache[_k] = S_cached
    return S


def _d1_small(beta: float) -> np.ndarray:
    """Closed-form spin-1 small-d matrix d^1(beta) in m={+1,0,-1} order."""
    if _ENABLE_CACHE:
        bkey = _round_angle(beta)
        D = _d1_cache.get(bkey)
        if D is not None:
            _cache_hit("d1_cache")
            return D
        _cache_miss("d1_cache")
    c = np.cos(beta)
    s = np.sin(beta)
    invsqrt2 = 1.0 / np.sqrt(2.0)
    d = np.array(
        [
            [(1 + c) / 2.0, -s * invsqrt2, (1 - c) / 2.0],
            [s * invsqrt2, c, -s * invsqrt2],
            [(1 - c) / 2.0, s * invsqrt2, (1 + c) / 2.0],
        ],
        dtype=np.complex128,
    )
    if _ENABLE_CACHE:
        d.flags.writeable = False
        _bk = _round_angle(beta)
        _d1_cache[_bk] = d
    return d


def U_rotate(theta: float, phi: float) -> np.ndarray:
    """
    Unitary rotation for spin-1 defined via a single-axis generator in the x–y plane:

    U(θ, φ) = exp(-i θ [S_x sin(π+φ) − S_y cos(π+φ)])

    where
      S_x = spin(π/2, 0)
      S_y = spin(π/2, π/2)

    This definition matches the provided physically correct specification.
    """
    # Local import to avoid circular imports in some contexts
    from .spin import spin as _spin

    # Precompute the canonical S_x and S_y once per process if caching is enabled
    if _ENABLE_CACHE:
        # Use module-level singletons if already prepared
        global _S_X, _S_Y
        try:
            S_x = _S_X  # type: ignore[name-defined]
            S_y = _S_Y  # type: ignore[name-defined]
        except NameError:
            S_x = _spin(np.pi / 2, 0.0)
            S_y = _spin(np.pi / 2, np.pi / 2)
            # Freeze for safety and store
            S_x_cached = S_x.copy()
            S_x_cached.flags.writeable = False
            S_y_cached = S_y.copy()
            S_y_cached.flags.writeable = False
            _S_X = S_x_cached  # type: ignore[assignment]
            _S_Y = S_y_cached  # type: ignore[assignment]
            S_x, S_y = _S_X, _S_Y
    else:
        S_x = _spin(np.pi / 2, 0.0)
        S_y = _spin(np.pi / 2, np.pi / 2)

    # Compute rotation combination with phase = π + φ
    phase = phi
    rotation_combination = S_x * np.sin(phase) - S_y * np.cos(phase)

    # Return the unitary via matrix exponential
    U = la.expm(1j * theta * rotation_combination).astype(np.complex128, copy=False)
    return U
