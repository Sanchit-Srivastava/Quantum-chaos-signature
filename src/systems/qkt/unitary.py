"""
Quantum Kicked Top (QKT) unitary evolution operators.

This module provides the quantum kicked top model, which simulates
chaotic classical dynamics in quantum systems through periodic kicking.
"""

from __future__ import annotations

import os
import numpy as np
from scipy.linalg import expm as _expm
from ...core.operators.spin import spin
from ...core.math.tools import normalize_angle as _norm_angle
from ...utils.cache import (
    register_cache as _register_cache,
    record_hit as _cache_hit,
    record_miss as _cache_miss,
    round_angle as _round_angle,
)

_ENABLE_CACHE = os.environ.get("CONTEXTUALITY_CACHE", "1") != "0"

# The code uses the dimensionless precession parameter p, with physical
# rotation angle alpha = pi * p. For spin 1, alpha has period 2*pi, so p has
# period 2.
_PRECESSION_PERIOD = 2.0

# simple caches (registered below)
_U_once_cache: dict[tuple[float, float], np.ndarray] = {}
_Sz_cache: np.ndarray | None = None
_Sz2_cache: np.ndarray | None = None
_Ukick_cache: dict[float, np.ndarray] = {}

# Register caches for instrumentation
_register_cache(
    "qkt_U_once_cache",
    size_fn=lambda: len(_U_once_cache),
    clear_fn=_U_once_cache.clear,
)
_register_cache(
    "qkt_Ukick_cache",
    size_fn=lambda: len(_Ukick_cache),
    clear_fn=_Ukick_cache.clear,
)


def _get_Sz() -> np.ndarray:
    global _Sz_cache
    if _Sz_cache is None:
        _Sz_cache = spin(0.0, 0.0)
    return _Sz_cache


def _get_Sz2() -> np.ndarray:
    global _Sz2_cache
    if _Sz2_cache is None:
        Sz = _get_Sz()
        _Sz2_cache = Sz @ Sz
    return _Sz2_cache


def _get_Ukick(k: float) -> np.ndarray:
    kf = float(k)
    if _ENABLE_CACHE:
        Uk = _Ukick_cache.get(kf)
        if Uk is not None:
            _cache_hit("qkt_Ukick_cache")
            return Uk
        _cache_miss("qkt_Ukick_cache")
    Sz2 = _get_Sz2()
    Uk = _expm(-1j * 0.5 * kf * Sz2)
    if _ENABLE_CACHE:
        _Ukick_cache[kf] = Uk
    return Uk


def U_qkt(p: float, k: float, n: int) -> np.ndarray:
    """Return (U_once)^n for the quantum kicked top.

    The dimensionless precession parameter ``p`` gives the physical rotation
    angle ``pi * p``. For the spin-1 representation used here, the rotation is
    therefore periodic under ``p -> p + 2m``. We normalize ``p`` into ``[0, 2)``
    before forming the cache key. The kick strength ``k`` is not normalized;
    forcing a wrap could conflate distinct dynamics when phases matter. We
    still round ``k`` for stable float keys.

    Note: This period is specific to the integer-spin (j=1) implementation.
    """
    p_norm = _norm_angle(float(p), period=_PRECESSION_PERIOD)
    key = (_round_angle(p_norm), _round_angle(float(k)))
    if _ENABLE_CACHE:
        U_once = _U_once_cache.get(key)
        if U_once is not None:
            _cache_hit("qkt_U_once_cache")
        else:
            _cache_miss("qkt_U_once_cache")
            S_y = spin(np.pi / 2, np.pi / 2)
            U_rot = _expm(-1j * np.pi * p_norm * S_y)  # p multiplied by π
            U_kick = _get_Ukick(k)
            U_once = U_kick @ U_rot
            _U_once_cache[key] = U_once
    else:
        S_y = spin(np.pi / 2, np.pi / 2)
        U_rot = _expm(-1j * np.pi * p_norm * S_y)  # p multiplied by π
        U_kick = _get_Ukick(k)
        U_once = U_kick @ U_rot
    return np.linalg.matrix_power(U_once, n)
