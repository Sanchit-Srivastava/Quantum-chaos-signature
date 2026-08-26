"""Dispatch a YAML calculation to a paper or validation workflow."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg", force=True)

from .analysis import run_ftle
from .candidate_validation import run_candidate_validation
from .classical import run_classical
from .controls import run_controls
from .global_sweep import run_global
from .hybrid import run_hybrid
from .io import load_config, preflight_output, resolve_path, save_results
from .validation import run_validation


RunFunction = Callable[[dict, int, int], tuple[dict, dict, dict, dict]]
RUNNERS: dict[str, RunFunction] = {
    "global_soft_occupancy": run_global,
    "classical_phase_space": run_classical,
    "hybrid_phase_space": run_hybrid,
    "ftle_comparison": run_ftle,
    "negative_controls": run_controls,
    "optimizer_validation": run_validation,
    "kcbs_candidate_validation": run_candidate_validation,
}


def _effective_config(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    workers: int | None = None,
) -> dict:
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
    return effective


def preflight_publication_config(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    workers: int | None = None,
    overwrite: bool = False,
) -> dict[str, int | str]:
    """Validate one calculation target and report storage headroom."""

    effective = _effective_config(
        config_path, output_dir=output_dir, workers=workers
    )
    return preflight_output(effective, overwrite=overwrite)


def run_publication_config(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    workers: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Run one YAML calculation and save its data, tables, and figures."""

    effective = _effective_config(
        config_path, output_dir=output_dir, workers=workers
    )
    experiment = str(effective["experiment"])
    resolved_workers = int(effective["workers"])
    seed = int(effective.get("seed", 0))
    preflight = preflight_output(effective, overwrite=overwrite)
    effective["output_preflight"] = {
        "estimated_result_bytes": preflight["estimated_result_bytes"],
        "minimum_free_bytes": preflight["minimum_free_bytes"],
    }

    arrays, summary, figures, tables = RUNNERS[experiment](
        effective, seed, resolved_workers
    )
    output = save_results(
        effective,
        arrays,
        summary,
        figures,
        tables,
        overwrite=overwrite,
    )
    if summary.get("paper_quality_status") == "failed":
        reason = str(summary.get("paper_quality_failure", "incomplete result"))
        raise RuntimeError(f"{reason}; diagnostic bundle saved to {output}")
    return output
