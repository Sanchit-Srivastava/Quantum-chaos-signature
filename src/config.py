"""Run configuration dataclass and loaders.

A single, explicit configuration object that can be serialized (JSON)
or optionally (YAML) describing an experiment run.

The design intentionally keeps a minimal *core* surface:

    RunConfig(experiment="kcbs_scan", seed=0, output="results/kcbs_scan",
              n_points=8, n_trials=2, params={})

Researchers (physicists) can edit a small JSON file instead of passing a long
list of CLI flags; overrides are still possible via CLI.

YAML support is optional: if PyYAML is present it is used; otherwise only JSON
files are accepted (.json extension). No new dependency is introduced.

Future extensions (later phases) can add experiment‑specific structured fields
(e.g. contour resolution vs iterations) while preserving backward compatible
keys here or migrating into `params`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict
import json

__all__ = ["RunConfig", "load_run_config", "config_to_dict"]


@dataclass
class RunConfig:
    """Configuration for a single experiment run.

    Attributes:
        experiment: Name of the experiment (e.g. "kcbs_scan").
        seed: Random seed for reproducibility (numpy global seed).
        output: Output directory path (created if missing).
        n_points: Generic grid resolution (used by kcbs_scan for now).
        n_trials: Generic count of optimization trials per grid point.
        params: Additional free-form parameters (experiment specific) kept
                separate to avoid frequent dataclass changes.
    """

    experiment: str
    seed: int = 0
    output: str = "results/run"
    n_points: int = 8
    n_trials: int = 2
    params: Dict[str, Any] = field(default_factory=dict)

    def merge_overrides(self, **overrides: Any) -> None:
        """Apply simple overrides (ignored if value is None).
        Only known top-level fields or params[*] accepted.
        """
        for k, v in overrides.items():
            if v is None:
                continue
            if hasattr(self, k):  # top-level attribute
                setattr(self, k, v)
            else:
                # store into params namespace
                self.params[k] = v

    @property
    def output_path(self) -> Path:
        return Path(self.output)

    def resolved_output_path(self) -> Path:
        """Return output path with environment override applied."""
        from .utils.output_manager import resolve_results_path

        return resolve_results_path(self.output)


def _coerce_int(d: Dict[str, Any], key: str, default: int) -> int:
    v = d.get(key, default)
    try:
        return int(v)
    except Exception:
        raise ValueError(f"Invalid integer for '{key}': {v!r}") from None


def _coerce_str(d: Dict[str, Any], key: str, default: str) -> str:
    v = d.get(key, default)
    if not isinstance(v, str):
        raise ValueError(f"Invalid string for '{key}': {v!r}")
    return v


def _dict_to_runconfig(payload: Dict[str, Any]) -> RunConfig:
    if "experiment" not in payload:
        raise ValueError("Config missing required field 'experiment'")
    experiment = _coerce_str(payload, "experiment", "")
    seed = _coerce_int(payload, "seed", 0)
    
    # Handle both "output" and "output_dir" fields
    output = payload.get("output") or payload.get("output_dir", "results/run")
    if not isinstance(output, str):
        output = str(output)
    
    n_points = _coerce_int(payload, "n_points", 8)
    n_trials = _coerce_int(payload, "n_trials", 2)
    
    # Handle both "params" and "parameters" fields
    params = payload.get("params") or payload.get("parameters") or {}
    if not isinstance(params, dict):
        raise ValueError("'params' or 'parameters' must be a mapping if provided")
    
    # Filter out known keys so free-form extras (top-level) move into params
    known = {"experiment", "seed", "output", "output_dir", "n_points", "n_trials", "params", "parameters", "name"}
    for k, v in payload.items():
        if k not in known:
            params.setdefault(k, v)
    return RunConfig(
        experiment=experiment,
        seed=seed,
        output=output,
        n_points=n_points,
        n_trials=n_trials,
        params=params,
    )


def load_run_config(path: str | Path) -> RunConfig:
    """Load a RunConfig from JSON or (optionally) YAML.

    Parameters:
        path: Path to .json or .yml/.yaml configuration file.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    suffix = p.suffix.lower()
    text = p.read_text(encoding="utf-8")
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in {".yml", ".yaml"}:
        try:  # optional dependency
            import yaml  # type: ignore
        except Exception as e:  # pragma: no cover - optional path
            raise RuntimeError(
                "YAML config requested but PyYAML not installed. Install PyYAML or use JSON."
            ) from e
        data = yaml.safe_load(text)  # type: ignore
    else:
        raise ValueError("Unsupported config extension (use .json, .yml, or .yaml)")
    if not isinstance(data, dict):
        raise ValueError("Top-level config must be a JSON/YAML object mapping")
    return _dict_to_runconfig(data)


def config_to_dict(cfg: RunConfig) -> Dict[str, Any]:
    """Serialize config (excluding derived helpers)."""
    d = asdict(cfg)
    return d
