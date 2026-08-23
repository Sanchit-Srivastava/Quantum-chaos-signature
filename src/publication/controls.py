"""Matched negative controls from the submitted appendix."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .analysis import (
    check_match,
    comparison_statistics,
    read_axis,
    read_field,
    read_scalar,
)
from .hybrid import hybrid_grid
from .io import file_sha256, load_data, resolve_path
from .metrics import (
    HybridSettings,
    KCBSSettings,
    derive_seed,
    require_complete_optimization,
)


CONTROL_NAMES = ("twist_only", "commuting", "random_matched")


def control_unitaries(
    *,
    p: float,
    kappa: float,
    random_seed: int,
) -> dict[str, np.ndarray]:
    """Construct the three single-step control unitaries."""

    from src.systems.controls import U_commuting, U_random_matched, U_twist_only

    return {
        "twist_only": U_twist_only(float(kappa), 1),
        "commuting": U_commuting(float(p), float(kappa), 1),
        "random_matched": U_random_matched(
            float(p), float(kappa), 1, seed=int(random_seed)
        ),
    }


def compute_control_fields(
    theta: Iterable[float],
    phi: Iterable[float],
    *,
    p: float,
    kappa: float,
    n_steps: int,
    kcbs: KCBSSettings,
    temporal: HybridSettings = HybridSettings(),
    seed: int = 0,
    random_seed: int = 0,
    workers: int = 1,
    controls: Iterable[str] = CONTROL_NAMES,
    deduplicate_sphere: bool = True,
    progress: bool = True,
) -> dict[str, np.ndarray | dict[str, np.ndarray]]:
    """Compute matched mean-based hybrid fields for selected controls."""

    theta_values = np.asarray(tuple(theta), dtype=float)
    phi_values = np.asarray(tuple(phi), dtype=float)
    requested = tuple(controls)
    unknown = set(requested) - set(CONTROL_NAMES)
    if unknown:
        raise ValueError(f"unknown controls: {', '.join(sorted(unknown))}")

    unitaries = control_unitaries(
        p=float(p), kappa=float(kappa), random_seed=int(random_seed)
    )
    output: dict[str, np.ndarray | dict[str, np.ndarray]] = {
        "theta": theta_values,
        "phi": phi_values,
        "unitaries": {name: unitaries[name] for name in requested},
    }
    for control_index, name in enumerate(requested):
        output[name] = hybrid_grid(
            unitaries[name],
            theta_values,
            phi_values,
            n_steps=n_steps,
            kcbs=kcbs,
            temporal=temporal,
            seed=derive_seed(seed, control_index),
            workers=workers,
            deduplicate_sphere=deduplicate_sphere,
            progress=progress,
        )
    return output


def summarize_control_fields(
    ftle: np.ndarray,
    fields: dict[str, np.ndarray],
    *,
    ftle_threshold: float = 0.05,
) -> dict[str, dict[str, float | int]]:
    """Return Table-II statistics for named hybrid fields."""

    return {
        name: comparison_statistics(
            ftle,
            np.asarray(field, dtype=float),
            ftle_threshold=ftle_threshold,
        )
        for name, field in fields.items()
    }


def plot_control_fields(
    theta: np.ndarray, phi: np.ndarray, fields: dict[str, np.ndarray]
):
    """Plot the three matched negative-control fields."""

    import matplotlib.pyplot as plt

    names = list(fields)
    fig, axes = plt.subplots(
        len(names), 1, figsize=(6.8, 4.0 * len(names)), squeeze=False
    )
    for row, name in enumerate(names):
        axis = axes[row, 0]
        image = axis.contourf(phi, theta, fields[name], levels=30, cmap="magma")
        fig.colorbar(image, ax=axis).set_label(r"$K_{\mathrm{hybrid}}^{(\mu)}$")
        axis.set_title(name.replace("_", " "))
        axis.set_xlabel(r"$\phi$")
        axis.set_ylabel(r"$\theta$")
    fig.tight_layout()
    return fig


def run_controls(
    config: dict, seed: int, workers: int
) -> tuple[dict, dict, dict, dict]:
    """Run the three negative controls from their YAML configuration."""

    params = config["parameters"]
    input_name = config["inputs"]["comparison_data"]
    input_path = resolve_path(input_name)
    source = load_data(input_path)
    theta = read_axis(source, "theta")
    phi = read_axis(source, "phi")
    ftle = read_field(source, "ftle", theta, phi)
    qkt_hybrid = read_field(source, "hybrid_mean", theta, phi)

    p = float(params["p"])
    kappa = float(params["kappa"])
    n_steps = int(params["n_steps"])
    check_match("p", read_scalar(source, "p"), p)
    check_match("kappa", read_scalar(source, "kappa"), kappa)
    if int(read_scalar(source, "hybrid_n_steps")) != n_steps:
        raise ValueError("control n_steps does not match the hybrid input")

    ftle_n_steps = int(read_scalar(source, "ftle_n_steps"))
    ftle_transient = int(read_scalar(source, "ftle_transient"))
    project_initial = bool(read_scalar(source, "project_initial_tangent"))
    if ftle_n_steps != int(params["ftle_n_steps"]):
        raise ValueError("control FTLE n_steps mismatch")
    if ftle_transient != int(params["ftle_transient"]):
        raise ValueError("control FTLE transient mismatch")
    if project_initial != bool(params["project_initial_tangent"]):
        raise ValueError("control FTLE tangent convention mismatch")

    requested = tuple(params["controls"])
    random_seed = int(params["random_unitary_seed"])
    kcbs = KCBSSettings.from_mapping(params["kcbs"])
    if kcbs.constraint_policy == "feasible_slsqp":
        raise ValueError(
            "feasible_slsqp candidate configs currently support only "
            "hybrid_phase_space"
        )
    temporal = HybridSettings.from_mapping(params["temporal"])
    results = compute_control_fields(
        theta,
        phi,
        p=p,
        kappa=kappa,
        n_steps=n_steps,
        kcbs=kcbs,
        temporal=temporal,
        seed=seed,
        random_seed=random_seed,
        workers=workers,
        controls=requested,
        deduplicate_sphere=bool(params.get("deduplicate_sphere", True)),
    )
    completion_failures = []
    if bool(config.get("require_complete_optimization", False)):
        for name in requested:
            result = results[name]
            try:
                require_complete_optimization(
                    f"{name} control field",
                    result["optimizer_success_fraction"],
                    {
                        field_name: values
                        for field_name, values in result.items()
                        if field_name != "optimizer_success_fraction"
                        and not field_name.startswith("maximum_feasible_")
                        and field_name not in {
                            "maximum_replication_spread",
                            "hybrid_initializer_raw",
                            "hybrid_initializer_penalized",
                            "hybrid_penalty_gate_raw",
                            "hybrid_selected_initializer_raw",
                            "initializer_gate_valid_fraction",
                        }
                    },
                )
            except RuntimeError as exc:
                completion_failures.append(str(exc))

    fields = {
        name: np.asarray(results[name]["hybrid_mean"], dtype=float)
        for name in requested
    }
    summaries = summarize_control_fields(
        ftle,
        {"qkt": qkt_hybrid, **fields},
        ftle_threshold=float(params["ftle_threshold"]),
    )
    arrays: dict[str, object] = {
        "theta": theta,
        "phi": phi,
        "ftle": ftle,
        "qkt_hybrid_mean": qkt_hybrid,
        "p": p,
        "kappa": kappa,
        "hybrid_n_steps": n_steps,
        "ftle_n_steps": ftle_n_steps,
        "ftle_transient": ftle_transient,
        "project_initial_tangent": project_initial,
        "random_unitary_seed": random_seed,
    }
    for name in requested:
        for metric_name, values in results[name].items():
            arrays[f"{name}_{metric_name}"] = values
        arrays[f"{name}_unitary"] = results["unitaries"][name]

    summary = {
        "paper_quality_status": (
            "failed" if completion_failures else "complete"
        ),
        "paper_quality_failure": (
            "; ".join(completion_failures) if completion_failures else None
        ),
        "systems": summaries,
        "input": {"path": str(input_name), "sha256": file_sha256(input_path)},
        "kcbs_settings": kcbs,
        "temporal_settings": temporal,
        "random_unitary_seed": random_seed,
    }
    figures = {}
    try:
        figures["controls"] = plot_control_fields(theta, phi, fields)
    except Exception as exc:
        reason = f"control plot failed: {type(exc).__name__}: {exc}"
        previous = summary.get("paper_quality_failure")
        summary["paper_quality_status"] = "failed"
        summary["paper_quality_failure"] = (
            f"{previous}; {reason}" if previous else reason
        )
        summary["figure_plot_error"] = f"{type(exc).__name__}: {exc}"
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    tables = {
        "fields": {
            "theta": theta_grid,
            "phi": phi_grid,
            "ftle": ftle,
            "qkt_hybrid_mean": qkt_hybrid,
            **{f"{name}_hybrid_mean": field for name, field in fields.items()},
        },
        "control_summary": {
            "system": np.asarray(list(summaries)),
            **{
                metric: np.asarray([values[metric] for values in summaries.values()])
                for metric in next(iter(summaries.values()))
            },
        },
    }
    return arrays, summary, figures, tables
