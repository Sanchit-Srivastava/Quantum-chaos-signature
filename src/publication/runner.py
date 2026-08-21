"""Dispatch a YAML calculation to one of the six paper workflows."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg", force=True)

from .analysis import run_ftle
from .classical import run_classical
from .controls import run_controls
from .global_sweep import run_global
from .hybrid import run_hybrid
from .io import load_config, resolve_path, save_results
from .validation import run_validation


RunFunction = Callable[[dict, int, int], tuple[dict, dict, dict, dict]]
RUNNERS: dict[str, RunFunction] = {
    "global_soft_occupancy": run_global,
    "classical_phase_space": run_classical,
    "hybrid_phase_space": run_hybrid,
    "ftle_comparison": run_ftle,
    "negative_controls": run_controls,
    "optimizer_validation": run_validation,
}


def run_publication_config(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    workers: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Run one YAML calculation and save its data, tables, and figures."""

    config = load_config(config_path)
    experiment = str(config.get("experiment", ""))
    if experiment not in RUNNERS:
        choices = ", ".join(sorted(RUNNERS))
        raise ValueError(f"unknown experiment {experiment!r}; choose one of: {choices}")

    effective = deepcopy(config)
    if output_dir is not None:
        output = resolve_path(output_dir)
        try:
            effective["output_dir"] = output.relative_to(
                resolve_path(".")
            ).as_posix()
        except ValueError:
            effective["output_dir"] = str(output)
    resolved_workers = int(config.get("workers", 1) if workers is None else workers)
    effective["workers"] = resolved_workers
    seed = int(config.get("seed", 0))

    arrays, summary, figures, tables = RUNNERS[experiment](
        effective, seed, resolved_workers
    )
    return save_results(
        effective,
        arrays,
        summary,
        figures,
        tables,
        overwrite=overwrite,
    )
