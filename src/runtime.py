"""Runtime utilities for experiments (single-user lean environment).

Provides:
- set_seed(seed): deterministic numpy randomness
- clear_caches(): clears known module-level caches (spin operators, KCBS cached optimizer)
- get_cache_stats(): summary of cache sizes
- stamp_metadata(path, **extras): writes JSON with run metadata (git hash optional)

Designed to stay lightweight; no external dependencies beyond stdlib + numpy.
"""

from __future__ import annotations

import json
import os
import time
import hashlib
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np

# Attempt optional git commit hash retrieval (fail silent)


def _git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return None


def set_seed(seed: int) -> None:
    """Set global numpy RNG seed for reproducibility."""
    np.random.seed(seed)


def clear_caches() -> None:
    """Clear known caches (spin operator caches + cached KCBS optimizer)."""
    # Spin operator caches (if loaded)
    try:
        from src.core.operators import spin as _spin_mod  # type: ignore

        for name in ("_spin_cache", "_d1_cache"):
            if hasattr(_spin_mod, name):
                getattr(_spin_mod, name).clear()  # type: ignore[attr-defined]
    except Exception:
        pass
    # KCBS optimizer caches (if available)
    try:
        from src.kcbs import optimize as _kcbs_mod  # type: ignore

        if hasattr(_kcbs_mod, "_cache"):
            _kcbs_mod._cache.clear()  # type: ignore[attr-defined]
    except Exception:
        pass


def get_cache_stats() -> Dict[str, Any]:
    """Return a lightweight snapshot of cache sizes."""
    stats: Dict[str, Any] = {}
    try:
        from src.core.operators import spin as _spin_mod  # type: ignore

        stats["spin_cache_size"] = len(getattr(_spin_mod, "_spin_cache", {}))
        stats["d1_cache_size"] = len(getattr(_spin_mod, "_d1_cache", {}))
    except Exception:
        stats["spin_cache_size"] = None
        stats["d1_cache_size"] = None
    try:
        from src.kcbs import optimize as _kcbs_mod  # type: ignore

        stats["kcbs_cached"] = len(getattr(_kcbs_mod, "_cache", {}))
    except Exception:
        stats["kcbs_cached"] = None
    return stats


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stamp_metadata(out_dir: str | Path, **extras: Any) -> Path:
    """Write metadata.json for a run (parameters, environment, code hash).

    Parameters:
        out_dir: directory where metadata.json will be written (created if needed)
        **extras: additional serializable fields

    Returns:
        Path to written metadata.json
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    core_files = [
        "src/kcbs/optimize.py",
        "src/kcbs/objective.py",
        "src/core/operators/spin.py",
        "src/core/states/basis.py",
    ]
    code_hashes = {}
    for rel in core_files:
        p = Path(rel)
        if p.exists():
            try:
                code_hashes[rel] = _hash_file(p)
            except Exception:
                code_hashes[rel] = None

    # Include lightweight and detailed cache info:
    # - cache_stats: legacy lightweight sizes
    # - cache_registry: full per-cache metrics (hits/misses/size/hit_rate)
    from src.utils.cache import cache_registry_snapshot  # local import to avoid cycles

    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_commit(),
        "seed": getattr(
            np.random, "_last_seed", None
        ),  # not standard; kept for symmetry
        "cache_stats": get_cache_stats(),
        "cache_registry": cache_registry_snapshot(),
        "code_hashes": code_hashes,
    }
    meta.update(extras)

    path = out / "metadata.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


def run_manifest(out_dir: str | Path, **extras: Any) -> Path:
    """Write a richer manifest.json including full cache registry snapshot.

    Adds:
        cache_registry: detailed per-cache metrics (hits, misses, size, hit_rate)
        Provided extras merged at top-level.
    """
    from src.utils.cache import cache_registry_snapshot  # local import (lightweight)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    snapshot = cache_registry_snapshot()
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": _git_commit(),
        "cache_registry": snapshot,
    }
    meta.update(extras)
    path = out / "manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


__all__ = [
    "set_seed",
    "clear_caches",
    "get_cache_stats",
    "stamp_metadata",
    "run_manifest",
]
