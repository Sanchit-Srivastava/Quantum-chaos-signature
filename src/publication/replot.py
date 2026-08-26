"""Regenerate figures from an existing result directory."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .analysis import plot_ftle_comparison, plot_hybrid_distributions
from .classical import plot_classical_portrait
from .controls import plot_control_fields
from .global_sweep import plot_soft_occupancy
from .hybrid import plot_hybrid_field, plot_policy_comparison
from .io import load_config, load_data, resolve_path


def figures_from_saved(config: dict, data: dict[str, np.ndarray]) -> dict:
    """Build figures using the experiment named explicitly in config.yaml."""

    experiment = config["experiment"]
    params = config["parameters"]
    if experiment == "global_soft_occupancy":
        name = str(config.get("figure_name", "figure_1"))
        return {
            name: plot_soft_occupancy(
                data["kappas"], data["soft_occupancy"], data["stderr"]
            )
        }
    if experiment == "classical_phase_space":
        name = str(config.get("figure_name", "classical_portrait"))
        return {
            name: plot_classical_portrait(
                data["theta_trajectories"],
                data["phi_trajectories"],
                marker_size=float(params.get("marker_size", 0.25)),
                marker_alpha=float(params.get("marker_alpha", 0.25)),
            )
        }
    if experiment == "hybrid_phase_space":
        name = str(config.get("figure_name", "hybrid_field"))
        figures = {
            name: plot_hybrid_field(
                data["theta"], data["phi"], data["hybrid_mean"]
            )
        }
        if "hybrid_initializer_raw" in data:
            policy = str(
                params.get("kcbs", {}).get(
                    "constraint_policy", "penalty_gate"
                )
            )
            if policy == "feasible_slsqp":
                figures[f"{name}_method_comparison"] = plot_policy_comparison(
                    data["theta"],
                    data["phi"],
                    data["hybrid_penalty_gate_raw"],
                    data["hybrid_mean"],
                    data["initializer_gate_valid_fraction"],
                )
        return figures
    if experiment == "kcbs_candidate_validation":
        figures = {}
        for kappa in params["kappas"]:
            label = f"{float(kappa):g}".replace("-", "minus_").replace(".", "p")
            figures[f"penalty_vs_feasible_kappa_{label}"] = (
                plot_policy_comparison(
                    data["theta"],
                    data["phi"],
                    data[f"kappa_{label}_hybrid_penalty_gate_raw"],
                    data[f"kappa_{label}_hybrid_mean"],
                    data[f"kappa_{label}_initializer_gate_valid_fraction"],
                )
            )
        return figures
    if experiment == "ftle_comparison":
        threshold = float(data["ftle_threshold"])
        return {
            "figure_3": plot_ftle_comparison(
                data["theta"],
                data["phi"],
                data["ftle"],
                data["hybrid_mean"],
                ftle_threshold=threshold,
            ),
            "figure_4": plot_hybrid_distributions(
                data["ftle"], data["hybrid_mean"], ftle_threshold=threshold
            ),
        }
    if experiment == "negative_controls":
        fields = {
            name: data[f"{name}_hybrid_mean"] for name in params["controls"]
        }
        return {"controls": plot_control_fields(data["theta"], data["phi"], fields)}
    if experiment == "optimizer_validation":
        return {}
    raise ValueError(f"unknown experiment in config.yaml: {experiment!r}")


def plot_results(
    result_dir: str | Path, *, formats: list[str] | None = None
) -> list[Path]:
    """Write figures beside data.npz using the saved YAML configuration."""

    directory = resolve_path(result_dir)
    config = load_config(directory / "config.yaml")
    data = load_data(directory / "data.npz")
    figures = figures_from_saved(config, data)
    requested = formats or config.get("plot_formats", ["pdf"])
    if isinstance(requested, str):
        requested = [requested]
    outputs: list[Path] = []
    try:
        for name, figure in figures.items():
            for suffix in requested:
                extension = str(suffix).lower().lstrip(".")
                if extension not in {"pdf", "png"}:
                    raise ValueError("formats may contain only pdf and png")
                output = directory / f"{name}.{extension}"
                figure.savefig(
                    output,
                    dpi=int(config.get("plot_dpi", 300)),
                    bbox_inches="tight",
                )
                outputs.append(output)
    finally:
        if figures:
            import matplotlib.pyplot as plt

            for figure in figures.values():
                plt.close(figure)
    return outputs
