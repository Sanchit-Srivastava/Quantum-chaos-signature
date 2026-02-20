"""
Lightweight numpy-aware cache utilities.

- Angle rounding helpers to produce stable float keys
- Read-only array caching to avoid accidental mutation
- Simple memoize decorator for pure functions with hashable args
"""

from __future__ import annotations

from typing import Any, Callable, TypeVar, Tuple
import numpy as np

F = TypeVar("F", bound=Callable[..., Any])


def round_angle(x: float, tol: float = 1e-12) -> float:
    """Round angle to nearest multiple of tol for stable dict keys."""
    return float(np.round(x / tol) * tol)


def freeze_array(a: np.ndarray) -> np.ndarray:
    """Return a read-only view/copy of array for safe caching."""
    if a.flags.writeable:
        a = a.copy()
    a.flags.writeable = False
    return a


def memoize(func: F) -> F:
    """Simple memoization for pure functions with hashable args."""
    cache: dict[Tuple[Any, ...], Any] = {}

    def wrapper(*args: Any, **kwargs: Any):  # type: ignore[misc]
        key = args
        if kwargs:
            # Preserve deterministic order
            key = key + tuple(sorted(kwargs.items()))
        if key in cache:
            return cache[key]
        out = func(*args, **kwargs)
        cache[key] = out
        return out

    # type: ignore[return-value]
    return wrapper  # pyright: ignore[reportReturnType]


# ---------------------------------------------------------------------------
# Cache Registry
# ---------------------------------------------------------------------------
from dataclasses import dataclass
from typing import Dict, Optional, Callable
import os as _os

_CACHE_ENABLED = _os.environ.get("CONTEXTUALITY_CACHE", "1") != "0"


@dataclass
class CacheInfo:
    name: str
    hits: int = 0
    misses: int = 0
    size_fn: Optional[Callable[[], int]] = None
    clear_fn: Optional[Callable[[], None]] = None

    def size(self) -> Optional[int]:  # best-effort; may return None
        if self.size_fn is None:
            return None
        try:
            return int(self.size_fn())
        except Exception:
            return None

    def clear(self) -> None:
        if self.clear_fn is None:
            return
        try:
            self.clear_fn()
        except Exception:
            pass


_CACHE_REGISTRY: Dict[str, CacheInfo] = {}


def register_cache(
    name: str,
    size_fn: Optional[Callable[[], int]] = None,
    clear_fn: Optional[Callable[[], None]] = None,
) -> None:
    if name not in _CACHE_REGISTRY:
        _CACHE_REGISTRY[name] = CacheInfo(name=name, size_fn=size_fn, clear_fn=clear_fn)


def _get_ci(name: str) -> CacheInfo:
    ci = _CACHE_REGISTRY.get(name)
    if ci is None:
        ci = CacheInfo(name=name)
        _CACHE_REGISTRY[name] = ci
    return ci


def record_hit(name: str) -> None:
    if not _CACHE_ENABLED:
        return
    _get_ci(name).hits += 1


def record_miss(name: str) -> None:
    if not _CACHE_ENABLED:
        return
    _get_ci(name).misses += 1


def cache_registry_snapshot() -> Dict[str, Dict[str, float | int | None]]:
    out: Dict[str, Dict[str, float | int | None]] = {}
    for name, ci in _CACHE_REGISTRY.items():
        size = ci.size()
        hits = ci.hits
        misses = ci.misses
        total = hits + misses
        hit_rate: float | None = None
        if total > 0:
            hit_rate = hits / total
        out[name] = {
            "hits": hits,
            "misses": misses,
            "size": size,
            "hit_rate": hit_rate,
        }
    return out


__all__ = [
    "round_angle",
    "freeze_array",
    "memoize",
    "register_cache",
    "record_hit",
    "record_miss",
    "cache_registry_snapshot",
    "CacheInfo",
]
