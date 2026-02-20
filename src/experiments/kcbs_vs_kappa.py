"""KCBS-vs-kappa experiment wrapper for the unified runner.

This experiment sweeps kick strength (kappa, κ) and aggregates KCBS contextuality
metrics across a (theta, phi) SCS grid and time.
"""

from __future__ import annotations

import numpy as np
import json
import os
from pathlib import Path  # noqa: F401

from datetime import datetime

from src.config import RunConfig
from src.run_context import RunContext
from src.qkt.lyapunov import (
    kcbs_violation_count_vs_kappa,
    kcbs_max_violation_vs_kappa,
    kcbs_violation_binary_vs_kappa,
    kcbs_violation_count_vs_kappa_haar,
    kcbs_max_violation_vs_kappa_haar,
    kcbs_violation_binary_vs_kappa_haar,
    kcbs_violation_soft_binary_vs_kappa_haar,
)

__all__ = ["run_kcbs_vs_kappa"]


def plot_kcbs_metric_vs_kappa(kappas, values, title, save_path=None, errors=None):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    if errors is not None:
        plt.errorbar(kappas, values, yerr=errors, fmt="o-", markersize=4, capsize=3)
    else:
        plt.plot(kappas, values, "o-", markersize=4)
    plt.title(title)
    plt.xlabel("Kappa")
    plt.ylabel("Metric")
    plt.grid(True)
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()


def run_kcbs_vs_kappa(cfg: RunConfig, ctx: RunContext) -> None:
    """Run KCBS-vs-kappa experiment (KCBS metric vs kappa sweep).

    Computes either the average violation weight (sum mode) or average maximum
    violation (max mode) per grid point for a sweep of kappa values.

    Parameters from cfg.params:
        p: QKT precession parameter (default: 0.5)
        kmin: minimum kappa in radians (default: 0.0)
        kmax: maximum kappa in radians (default: π)
        Nk: number of kappa points (default: 32 or cfg.n_points)
        steps: number of QKT time steps (default: 10 or cfg.n_trials)
        resolution: grid resolution for theta,phi (default: 10) - used when sampling_method="grid"
        n_samples: number of Haar samples (default: 100) - used when sampling_method="haar"
        sampling_method: "grid" for uniform grid, "haar" for Haar-uniform Monte Carlo (default: "haar")
        tol: tolerance added to classical bound 2 (default: 0.01)
        mode: "sum" for accumulated violations, "max" for maximum violations (default: "sum")
        kcbs_trials: multi-start optimization trials per KCBS evaluation (default: 3)
        normalize: if True and mode="max", normalize to [0,1] scale (default: True)
        save_plot: whether to save plot (default: True)
        show_plot: whether to show plot (default: False)
        workers: number of parallel workers (optional, uses env if not set)

    Outputs:
        data.npz: Contains kappas, metric array, errors (for Haar), and all parameters
        kcbs_vs_kappa_sweep.png: Plot of metric vs kappa (with error bars for Haar)
        kcbs_vs_kappa_*.md: Markdown log with run metadata
    """
    # Extract parameters with defaults
    p = float(cfg.params.get("p", 0.5))
    kmin = float(cfg.params.get("kmin", 0.0))
    kmax = float(cfg.params.get("kmax", np.pi))
    # Use n_points from config if Nk not explicitly set
    Nk = int(cfg.params.get("Nk", cfg.n_points if cfg.n_points else 32))
    # Use n_trials from config if steps not explicitly set
    steps = int(cfg.params.get("steps", cfg.n_trials if cfg.n_trials else 10))
    kcbs_trials = int(cfg.params.get("kcbs_trials", 3))
    resolution = int(cfg.params.get("resolution", 10))
    n_samples = int(cfg.params.get("n_samples", 100))
    sampling_method = str(cfg.params.get("sampling_method", "haar")).lower()
    tol = float(cfg.params.get("tol", 0.01))
    save_plot = bool(cfg.params.get("save_plot", True))
    show_plot = bool(cfg.params.get("show_plot", False))

    # Parameters for mode selection
    mode = str(cfg.params.get("mode", "sum")).lower()
    normalize = bool(cfg.params.get("normalize", True))

    # Unified directory structure provided by runner
    out_dir = cfg.output_path
    data_dir_path = out_dir / "data"
    plots_dir_path = out_dir / "plots"
    data_dir_path.mkdir(parents=True, exist_ok=True)
    plots_dir_path.mkdir(parents=True, exist_ok=True)

    # Generate kappa sweep
    kappas = np.linspace(kmin, kmax, Nk)

    # Compute violations based on mode and sampling method
    # Note: The underlying function respects CONTEXTUALITY_WORKERS env var
    # which may have been set by run.py based on --workers flag
    # Set an environment variable so downstream kcbs optimizer picks it up (non-invasive)
    os.environ["KCBS_TRIALS"] = str(kcbs_trials)

    # Track whether we have standard errors (only for Haar sampling)
    stderrs = None

    if sampling_method == "haar":
        # Use Haar-uniform Monte Carlo sampling for physically correct spherical average
        seed = cfg.seed if cfg.seed is not None else None
        soft_width = float(cfg.params.get("soft_width", 0.05))
        if mode == "max":
            violations, stderrs = kcbs_max_violation_vs_kappa_haar(
                p,
                kappas,
                n_steps=steps,
                n_samples=n_samples,
                tolerance=tol,
                normalize=normalize,
                seed=seed,
            )
            metric_name = "max_violations" if normalize else "max_excess"
        elif mode == "binary":
            violations, stderrs = kcbs_violation_binary_vs_kappa_haar(
                p, kappas, n_steps=steps, n_samples=n_samples, tolerance=tol, seed=seed
            )
            metric_name = "binary_counts"
        elif mode == "soft_binary":
            violations, stderrs = kcbs_violation_soft_binary_vs_kappa_haar(
                p,
                kappas,
                n_steps=steps,
                n_samples=n_samples,
                tolerance=tol,
                soft_width=soft_width,
                seed=seed,
            )
            metric_name = "soft_binary_counts"
        else:
            # Default to sum mode
            violations, stderrs = kcbs_violation_count_vs_kappa_haar(
                p, kappas, n_steps=steps, n_samples=n_samples, tolerance=tol, seed=seed
            )
            metric_name = "violation_counts"
    else:
        # Grid-based sampling (non-uniform on sphere)
        if mode == "max":
            violations = kcbs_max_violation_vs_kappa(
                p,
                kappas,
                n_steps=steps,
                resolution=resolution,
                tolerance=tol,
                normalize=normalize,
            )
            metric_name = "max_violations" if normalize else "max_excess"
        elif mode == "binary":
            violations = kcbs_violation_binary_vs_kappa(
                p, kappas, n_steps=steps, resolution=resolution, tolerance=tol
            )
            metric_name = "binary_counts"
        elif mode == "soft_binary":
            raise ValueError(
                'mode="soft_binary" is currently supported only for sampling_method="haar"'
            )
        else:
            # Default to sum mode
            violations = kcbs_violation_count_vs_kappa(
                p, kappas, n_steps=steps, resolution=resolution, tolerance=tol
            )
            metric_name = "violation_counts"

    # Save numerical data with timestamp
    timestamp_data = datetime.now().strftime("%Y%m%d_%H%M%S")
    data_file = data_dir_path / f"kcbs_vs_kappa_{timestamp_data}.npz"
    save_data = {
        "kappas": kappas,
        metric_name: violations,  # Use appropriate metric name based on mode
        "p": p,
        "kmin": kmin,
        "kmax": kmax,
        "Nk": Nk,
        "steps": steps,
        "tol": tol,
        "mode": mode,
        "sampling_method": sampling_method,
    }
    if sampling_method == "haar":
        save_data["n_samples"] = n_samples
        if mode == "soft_binary":
            save_data["soft_width"] = float(cfg.params.get("soft_width", 0.05))
        if stderrs is not None:
            save_data["stderrs"] = stderrs
    else:
        save_data["resolution"] = resolution
    if mode == "max":
        save_data["normalize"] = normalize
    np.savez_compressed(data_file, **save_data)

    # Generate and save plot
    if save_plot or show_plot:
        # Add timestamp to filename to avoid overwriting previous plots
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_with_timestamp = f"kcbs_vs_kappa_sweep_{timestamp}"

        # Use the simplified plot function that only shows the main plot (single y-axis)
        if mode == "max":
            title_metric = "max violation"
        elif mode == "binary":
            title_metric = "binary count"
        elif mode == "soft_binary":
            title_metric = "soft-binary"
        else:
            title_metric = "violation weight"

        # Build title with sampling method info
        if sampling_method == "haar":
            if mode == "soft_binary":
                sampling_info = f"Haar n={n_samples}, soft_width={float(cfg.params.get('soft_width', 0.05))}"
            else:
                sampling_info = f"Haar n={n_samples}"
        else:
            sampling_info = f"grid res={resolution}"
        plot_title = f"KCBS {title_metric} vs kappa (p={p:.2f}, steps={steps}, {sampling_info}, mode={mode})"

        if save_plot:
            save_path = plots_dir_path / f"{filename_with_timestamp}.png"
            plot_kcbs_metric_vs_kappa(
                kappas,
                violations,
                title=plot_title,
                save_path=str(save_path),
                errors=stderrs,
            )
            print(f"Saved plot: {save_path}")

        if show_plot:
            # For showing, create plot without saving
            plot_kcbs_metric_vs_kappa(
                kappas, violations, title=plot_title, save_path=None, errors=stderrs
            )
            try:
                import matplotlib.pyplot as plt

                plt.show()
            except ImportError:
                pass

    # Append to log following unified format
    run_stamp = datetime.now().strftime("%m%d_%H%M")
    log_file = out_dir / f"kcbs_vs_kappa_{run_stamp}.md"

    with open(log_file, "a") as f:
        # Write header for new per-run file
        f.write(f"# kcbs_vs_kappa - {run_stamp}\n\n")
        f.write("Run log for kcbs_vs_kappa experiment.\n\n")
        f.write("---\n\n")

        f.write(f"## Run at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # Parameters
        f.write("### Parameters\n")
        f.write("```json\n")
        params_dict = {
            "p": p,
            "kmin": kmin,
            "kmax": kmax,
            "Nk": Nk,
            "steps": steps,
            "tol": tol,
            "mode": mode,
            "sampling_method": sampling_method,
            "seed": cfg.seed,
            "kcbs_trials": kcbs_trials,
        }
        if sampling_method == "haar":
            params_dict["n_samples"] = n_samples
            if mode == "soft_binary":
                params_dict["soft_width"] = float(cfg.params.get("soft_width", 0.05))
        else:
            params_dict["resolution"] = resolution
        if mode == "max":
            params_dict["normalize"] = normalize
        json.dump(params_dict, f, indent=2)
        f.write("\n```\n\n")

        # Results summary
        f.write("### Results\n")
        f.write(f"- Mode: {mode}\n")
        f.write(f"- Sampling method: {sampling_method}\n")
        if sampling_method == "haar":
            f.write(f"- Number of Haar samples: {n_samples}\n")
        else:
            f.write(f"- Grid resolution: {resolution}\n")
        f.write(f"- Kappa range: [{kmin:.3f}, {kmax:.3f}]\n")
        f.write(f"- Kappa points: {Nk}\n")
        f.write(f"- Time steps: {steps}\n")
        metric_label = "violation" if mode == "max" else "violation count"
        f.write(f"- Max {metric_label}: {np.max(violations):.4f}\n")
        f.write(f"- Min {metric_label}: {np.min(violations):.4f}\n")
        if stderrs is not None:
            f.write(f"- Mean stderr: {np.mean(stderrs):.4f}\n")
        if mode == "max":
            f.write(f"- Normalized: {normalize}\n")
        f.write("\n")

        # Files
        f.write("### Output Files\n")
        if save_plot and plots_dir_path.exists():
            plot_files = sorted(plots_dir_path.glob("kcbs_vs_kappa_sweep_*.png"))
            if plot_files:
                latest_plot = plot_files[-1]
                f.write(f"- Plot: `{latest_plot.name}`\n\n")
                f.write(f"![KCBS vs kappa](plots/{latest_plot.name})\n\n")
        f.write(f"- Data: `{data_file.name}`\n\n")
        f.write("---\n\n")

    print(f"Updated log: {log_file}")

    # Write manifest for this run
    try:
        from src.runtime import run_manifest as _run_manifest

        _run_manifest(
            out_dir,
            report=str(log_file),
            data=str(data_file),
            experiment="kcbs_vs_kappa",
        )
    except Exception:
        pass
