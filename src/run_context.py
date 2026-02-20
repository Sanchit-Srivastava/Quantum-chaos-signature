"""RunContext: reproducible experiment execution environment.

Lightweight container for:
  - seeded numpy RNG
  - timestamp + git commit
  - environment snapshot (selected vars)
  - configuration reference
  - simple manifest writer

Design Notes:
  * Minimal surface for physicist collaborators: instantiate implicitly via
    helper function or context manager.
  * Pure stdlib + numpy only; no hidden side effects besides seeding.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Iterable
import os
import time
import json
import subprocess
import numpy as np

from .config import RunConfig, config_to_dict
from .utils.output_manager import resolve_results_path

__all__ = ["RunContext", "create_run_context"]

_DEFAULT_ENV_PREFIXES = ("OMP_", "MKL_", "OPENBLAS_", "NUMEXPR_", "BLAS", "LAPACK")


from typing import Optional, Iterable, Dict, Any

def _git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        )
        sha = out.decode().strip()
        return sha or None
    except Exception:  # pragma: no cover - gitless environment
        return None


def _collect_env(extra_keys: Optional[Iterable[str]] = None) -> Dict[str, str]:
    env = {}
    prefixes = _DEFAULT_ENV_PREFIXES
    for k, v in os.environ.items():
        if k.startswith(prefixes):
            env[k] = v
    if extra_keys:
        for k in extra_keys:
            v = os.environ.get(k)
            if v is not None:
                env[k] = v
    return env


@dataclass
class RunContext:
    """Holds metadata & state for a single experiment run."""

    config: RunConfig
    seed: int
    git_commit: str | None
    timestamp: str
    env: Dict[str, str]

    def manifest_dict(self, **extras: Any) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "timestamp": self.timestamp,
            "git_commit": self.git_commit,
            "seed": self.seed,
            "config": config_to_dict(self.config),
            "env": self.env,
        }
        d.update(extras)
        return d

    def write_manifest(self, out_dir: str or Path, **extras: Any) -> Path:
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        manifest = self.manifest_dict(**extras)
        out_path = p / "manifest.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        return out_path

    # Context manager API (optional convenience)
    def __enter__(self) -> "RunContext":  # pragma: no cover - trivial
        np.random.seed(self.seed)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # pragma: no cover - trivial
        pass


def create_run_context(
    config: RunConfig, extra_env_keys: Iterable[str] | None = None
) -> RunContext:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    git_sha = _git_commit()
    env_snapshot = _collect_env(extra_env_keys)
    config.output = str(resolve_results_path(config.output))
    ctx = RunContext(
        config=config,
        seed=config.seed,
        git_commit=git_sha,
        timestamp=ts,
        env=env_snapshot,
    )
    # Seed immediately so early computations are reproducible
    np.random.seed(ctx.seed)
    return ctx
