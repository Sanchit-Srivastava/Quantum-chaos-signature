"""Statistics and plots for the FTLE comparison and controls."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from scipy import stats

from .io import file_sha256, load_data, resolve_path
from .metrics import HybridSettings, temporal_regularity


def cohens_d(sample_a: np.ndarray, sample_b: np.ndarray) -> float:
    """Return pooled-standard-deviation Cohen's d for two samples."""

    a = np.asarray(sample_a, dtype=float)
    b = np.asarray(sample_b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 2 or b.size < 2:
        return float("nan")
    pooled_variance = (
        (a.size - 1) * np.var(a, ddof=1) + (b.size - 1) * np.var(b, ddof=1)
    ) / (a.size + b.size - 2)
    if pooled_variance <= 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled_variance))


def agreement_categories(
    ftle: np.ndarray,
    hybrid: np.ndarray,
    *,
    ftle_threshold: float = 0.05,
) -> tuple[np.ndarray, float, float]:
    """Classify regular/chaotic agreement using the submitted median split."""

    ftle_values = np.asarray(ftle, dtype=float)
    hybrid_values = np.asarray(hybrid, dtype=float)
    if ftle_values.shape != hybrid_values.shape:
        raise ValueError("ftle and hybrid fields must have the same shape")
    finite = np.isfinite(ftle_values) & np.isfinite(hybrid_values)
    if not np.any(finite):
        raise ValueError("ftle and hybrid fields contain no common finite values")

    hybrid_median = float(np.median(hybrid_values[finite]))
    ftle_chaotic = ftle_values >= float(ftle_threshold)
    hybrid_chaotic = hybrid_values >= hybrid_median
    categories = np.full(ftle_values.shape, -1, dtype=np.int8)
    categories[finite & ~ftle_chaotic & ~hybrid_chaotic] = 0
    categories[finite & ftle_chaotic & hybrid_chaotic] = 1
    categories[finite & ftle_chaotic & ~hybrid_chaotic] = 2
    categories[finite & ~ftle_chaotic & hybrid_chaotic] = 3
    agreement = float(np.mean(categories[finite] <= 1))
    return categories, agreement, hybrid_median


def comparison_statistics(
    ftle: np.ndarray,
    hybrid: np.ndarray,
    *,
    ftle_threshold: float = 0.05,
    hybrid_reference: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Compute the quantitative comparison reported with Figures 3 and 4."""

    ftle_values = np.asarray(ftle, dtype=float)
    hybrid_values = np.asarray(hybrid, dtype=float)
    if ftle_values.shape != hybrid_values.shape:
        raise ValueError("ftle and hybrid fields must have the same shape")
    finite = np.isfinite(ftle_values) & np.isfinite(hybrid_values)
    if np.count_nonzero(finite) < 3:
        raise ValueError("at least three common finite grid values are required")

    correlation_field = (
        hybrid_values
        if hybrid_reference is None
        else np.asarray(hybrid_reference, dtype=float)
    )
    if correlation_field.shape != ftle_values.shape:
        raise ValueError("hybrid_reference must have the same shape as ftle")
    correlation_finite = finite & np.isfinite(correlation_field)
    rho = float(
        stats.spearmanr(
            ftle_values[correlation_finite], correlation_field[correlation_finite]
        ).statistic
    )

    regular = hybrid_values[finite & (ftle_values < ftle_threshold)]
    chaotic = hybrid_values[finite & (ftle_values >= ftle_threshold)]
    effect_size = cohens_d(chaotic, regular)
    _, agreement, hybrid_median = agreement_categories(
        ftle_values, hybrid_values, ftle_threshold=ftle_threshold
    )

    return {
        "spearman_rho": rho,
        "cohens_d": effect_size,
        "agreement_fraction": agreement,
        "hybrid_median": hybrid_median,
        "hybrid_mean": float(np.mean(hybrid_values[finite])),
        "hybrid_mean_regular": float(np.mean(regular)),
        "hybrid_mean_chaotic": float(np.mean(chaotic)),
        "fraction_above_0p1": float(np.mean(hybrid_values[finite] > 0.1)),
        "n_regular": int(regular.size),
        "n_chaotic": int(chaotic.size),
        "n_finite": int(np.count_nonzero(finite)),
    }


def threshold_sensitivity(
    ftle: np.ndarray,
    hybrid: np.ndarray,
    thresholds: Iterable[float],
) -> dict[str, np.ndarray]:
    """Evaluate effect size and agreement across FTLE thresholds."""

    values = np.asarray(tuple(thresholds), dtype=float)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("thresholds must be a non-empty one-dimensional sequence")
    effect_sizes = np.empty(values.size, dtype=float)
    agreements = np.empty(values.size, dtype=float)
    for index, threshold in enumerate(values):
        result = comparison_statistics(ftle, hybrid, ftle_threshold=float(threshold))
        effect_sizes[index] = float(result["cohens_d"])
        agreements[index] = float(result["agreement_fraction"])
    return {
        "ftle_thresholds": values,
        "cohens_d": effect_sizes,
        "agreement_fraction": agreements,
    }


def detector_sensitivity(
    beta_series: np.ndarray,
    return_decay: np.ndarray,
    ftle: np.ndarray,
    *,
    tau_values: Iterable[float],
    eta_values: Iterable[float],
    ftle_threshold: float = 0.05,
) -> dict[str, np.ndarray]:
    """Re-evaluate the temporal detector without repeating KCBS optimization."""

    beta = np.asarray(beta_series, dtype=float)
    decay = np.asarray(return_decay, dtype=float)
    ftle_values = np.asarray(ftle, dtype=float)
    if beta.ndim != ftle_values.ndim + 1 or beta.shape[:-1] != ftle_values.shape:
        raise ValueError("beta_series must have shape ftle.shape + (n_steps,)")
    if decay.shape != ftle_values.shape:
        raise ValueError("return_decay must have the same shape as ftle")

    taus = np.asarray(tuple(tau_values), dtype=float)
    etas = np.asarray(tuple(eta_values), dtype=float)
    rho = np.full((taus.size, etas.size), np.nan, dtype=float)
    effect_size = np.full_like(rho, np.nan)
    mean_beta = np.mean(beta, axis=-1)

    for tau_index, tau in enumerate(taus):
        for eta_index, eta in enumerate(etas):
            hybrid = np.full(ftle_values.shape, np.nan, dtype=float)
            settings = HybridSettings(
                tau_pair=float(tau),
                tau_alt=float(tau),
                alt_threshold=float(eta),
            )
            for index in np.ndindex(ftle_values.shape):
                regularity = temporal_regularity(beta[index], settings)["regularity"]
                hybrid[index] = decay[index] * mean_beta[index] * (1.0 - regularity)
            result = comparison_statistics(
                ftle_values, hybrid, ftle_threshold=ftle_threshold
            )
            rho[tau_index, eta_index] = float(result["spearman_rho"])
            effect_size[tau_index, eta_index] = float(result["cohens_d"])

    return {
        "tau_values": taus,
        "eta_values": etas,
        "spearman_rho": rho,
        "cohens_d": effect_size,
    }


def plot_ftle_comparison(
    theta: np.ndarray,
    phi: np.ndarray,
    ftle: np.ndarray,
    hybrid: np.ndarray,
    *,
    ftle_threshold: float = 0.05,
):
    """Build the submitted three-panel FTLE/hybrid comparison."""

    import matplotlib.colors as colors
    import matplotlib.pyplot as plt

    categories, agreement, _ = agreement_categories(
        ftle, hybrid, ftle_threshold=ftle_threshold
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    image = axes[0].contourf(phi, theta, ftle, levels=30, cmap="magma")
    fig.colorbar(image, ax=axes[0], pad=0.02).set_label(r"$\lambda_T$")
    axes[0].set_title("(a) FTLE field")

    image = axes[1].contourf(phi, theta, hybrid, levels=30, cmap="magma")
    fig.colorbar(image, ax=axes[1], pad=0.02).set_label(
        r"$K_{\mathrm{hybrid}}^{(\mu)}$"
    )
    axes[1].set_title(r"(b) $K_{\mathrm{hybrid}}^{(\mu)}$")

    category_cmap = colors.ListedColormap(
        ["#3182bd", "#de2d26", "#fd8d3c", "#9ecae1"]
    )
    axes[2].pcolormesh(
        phi,
        theta,
        np.ma.masked_less(categories, 0),
        cmap=category_cmap,
        vmin=-0.5,
        vmax=3.5,
        shading="auto",
        rasterized=True,
    )
    scalar = plt.cm.ScalarMappable(
        cmap=category_cmap,
        norm=colors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], 4),
    )
    colorbar = fig.colorbar(scalar, ax=axes[2], ticks=[0, 1, 2, 3], pad=0.02)
    colorbar.set_ticklabels(
        ["Both reg.", "Both chaos", "FTLE ch.\nK reg.", "FTLE reg.\nK ch."]
    )
    axes[2].set_title(f"(c) Agreement ({100.0 * agreement:.0f}%)")

    for axis in axes:
        _style_spherical_axis(axis)
    fig.tight_layout()
    return fig


def plot_hybrid_distributions(
    ftle: np.ndarray,
    hybrid: np.ndarray,
    *,
    ftle_threshold: float = 0.05,
):
    """Plot the submitted regular/chaotic hybrid distributions."""

    import matplotlib.pyplot as plt

    finite = np.isfinite(ftle) & np.isfinite(hybrid)
    regular = hybrid[finite & (ftle < ftle_threshold)]
    chaotic = hybrid[finite & (ftle >= ftle_threshold)]
    effect_size = cohens_d(chaotic, regular)
    bins = np.linspace(0.0, max(float(np.max(hybrid[finite])), 1e-3), 50)

    fig, axis = plt.subplots(figsize=(5.5, 4.0))
    axis.hist(
        regular,
        bins=bins,
        alpha=0.6,
        color="#3182bd",
        label=rf"Regular ($\lambda_T < {ftle_threshold:g}$)",
        density=True,
    )
    axis.hist(
        chaotic,
        bins=bins,
        alpha=0.6,
        color="#de2d26",
        label=rf"Chaotic ($\lambda_T \geq {ftle_threshold:g}$)",
        density=True,
    )
    axis.set_xlabel(r"$K_{\mathrm{hybrid}}^{(\mu)}$")
    axis.set_ylabel("Density")
    axis.text(
        0.97,
        0.95,
        rf"Cohen's $d = {effect_size:.2f}$",
        transform=axis.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round", "fc": "white", "alpha": 0.8},
    )
    axis.legend()
    axis.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def _style_spherical_axis(axis) -> None:
    axis.set_xlabel(r"$\phi$")
    axis.set_ylabel(r"$\theta$")
    axis.set_xlim(-np.pi, np.pi)
    axis.set_ylim(0.0, np.pi)
    axis.set_xticks([-np.pi, -np.pi / 2.0, 0.0, np.pi / 2.0, np.pi])
    axis.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
    axis.set_yticks([0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0, np.pi])
    axis.set_yticklabels(["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])


def read_scalar(data: dict[str, np.ndarray], name: str) -> float | int | bool:
    value = np.asarray(data[name])
    if value.size != 1:
        raise ValueError(f"input field {name!r} must be scalar")
    return value.item()


def read_axis(data: dict[str, np.ndarray], name: str) -> np.ndarray:
    values = np.asarray(data[name], dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.all(np.diff(values) > 0.0):
        raise ValueError(f"input field {name!r} must be a strictly increasing axis")
    return values


def read_field(
    data: dict[str, np.ndarray], name: str, theta: np.ndarray, phi: np.ndarray
) -> np.ndarray:
    values = np.asarray(data[name], dtype=float)
    expected = (theta.size, phi.size)
    if values.shape != expected:
        raise ValueError(
            f"input field {name!r} has shape {values.shape}, expected {expected}"
        )
    return values


def check_match(label: str, actual: float, expected: float) -> None:
    if not np.isclose(float(actual), float(expected), rtol=0.0, atol=1e-12):
        raise ValueError(f"{label} mismatch: data has {actual}, config has {expected}")


def run_ftle(config: dict, seed: int, workers: int) -> tuple[dict, dict, dict, dict]:
    """Run the classical FTLE comparison used for Figures 3 and 4."""

    del seed
    from src.classical.ftle import ftle_grid

    params = config["parameters"]
    input_name = config["inputs"]["hybrid_data"]
    input_path = resolve_path(input_name)
    source = load_data(input_path)
    theta = read_axis(source, "theta")
    phi = read_axis(source, "phi")
    hybrid = read_field(source, "hybrid_mean", theta, phi)
    return_decay = read_field(source, "return_decay", theta, phi)
    beta_series = np.asarray(source["beta_series"], dtype=float)

    p = float(params["p"])
    kappa = float(params["kappa"])
    hybrid_n_steps = int(params["hybrid_n_steps"])
    check_match("p", read_scalar(source, "p"), p)
    check_match("kappa", read_scalar(source, "kappa"), kappa)
    if int(read_scalar(source, "n_steps")) != hybrid_n_steps:
        raise ValueError("hybrid n_steps mismatch")
    if beta_series.shape != (*hybrid.shape, hybrid_n_steps):
        raise ValueError("beta_series shape does not match the hybrid grid and n_steps")

    n_steps = int(params["n_steps"])
    transient = int(params["transient"])
    project_initial = bool(params["project_initial_tangent"])
    computed_theta, computed_phi, ftle = ftle_grid(
        p=p,
        kappa=kappa,
        n_steps=n_steps,
        transient=transient,
        theta_points=theta.size,
        phi_points=phi.size,
        theta_range=(float(theta[0]), float(theta[-1])),
        phi_range=(float(phi[0]), float(phi[-1])),
        workers=workers,
        project_initial=project_initial,
    )
    if not np.allclose(computed_theta, theta) or not np.allclose(computed_phi, phi):
        raise ValueError("computed FTLE grid does not match the hybrid grid")

    threshold = float(params["ftle_threshold"])
    statistics = comparison_statistics(ftle, hybrid, ftle_threshold=threshold)
    sensitivity = threshold_sensitivity(
        ftle, hybrid, params["sensitivity_thresholds"]
    )
    tau_values = params.get("detector_tau_values", [])
    eta_values = params.get("detector_eta_values", [])
    if bool(tau_values) != bool(eta_values):
        raise ValueError("detector tau and eta values must be supplied together")
    detector = None
    if tau_values:
        detector = detector_sensitivity(
            beta_series,
            return_decay,
            ftle,
            tau_values=tau_values,
            eta_values=eta_values,
            ftle_threshold=threshold,
        )

    arrays = {
        "theta": theta,
        "phi": phi,
        "hybrid_mean": hybrid,
        "ftle": ftle,
        "p": p,
        "kappa": kappa,
        "hybrid_n_steps": hybrid_n_steps,
        "ftle_n_steps": n_steps,
        "ftle_transient": transient,
        "ftle_threshold": threshold,
        "project_initial_tangent": project_initial,
        **{f"sensitivity_{name}": value for name, value in sensitivity.items()},
    }
    if detector is not None:
        arrays.update({f"detector_{name}": value for name, value in detector.items()})

    summary = {
        **statistics,
        "input": {"path": str(input_name), "sha256": file_sha256(input_path)},
        "threshold_sensitivity": {
            "cohens_d_min": float(np.nanmin(sensitivity["cohens_d"])),
            "cohens_d_max": float(np.nanmax(sensitivity["cohens_d"])),
            "agreement_min": float(np.nanmin(sensitivity["agreement_fraction"])),
            "agreement_max": float(np.nanmax(sensitivity["agreement_fraction"])),
        },
        "project_initial_tangent": project_initial,
    }
    if detector is not None:
        summary["detector_sensitivity"] = {
            "spearman_rho_min": float(np.nanmin(detector["spearman_rho"])),
            "spearman_rho_max": float(np.nanmax(detector["spearman_rho"])),
            "cohens_d_min": float(np.nanmin(detector["cohens_d"])),
            "cohens_d_max": float(np.nanmax(detector["cohens_d"])),
        }

    figures = {
        "figure_3": plot_ftle_comparison(
            theta, phi, ftle, hybrid, ftle_threshold=threshold
        ),
        "figure_4": plot_hybrid_distributions(
            ftle, hybrid, ftle_threshold=threshold
        ),
    }
    categories, _, _ = agreement_categories(
        ftle, hybrid, ftle_threshold=threshold
    )
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    tables = {
        "comparison": {
            "theta": theta_grid,
            "phi": phi_grid,
            "ftle": ftle,
            "hybrid_mean": hybrid,
            "agreement_category": categories,
        },
        "threshold_sensitivity": {
            "ftle_threshold": sensitivity["ftle_thresholds"],
            "cohens_d": sensitivity["cohens_d"],
            "agreement_fraction": sensitivity["agreement_fraction"],
        },
    }
    if detector is not None:
        tau_grid, eta_grid = np.meshgrid(
            detector["tau_values"], detector["eta_values"], indexing="ij"
        )
        tables["detector_sensitivity"] = {
            "tau": tau_grid,
            "eta": eta_grid,
            "spearman_rho": detector["spearman_rho"],
            "cohens_d": detector["cohens_d"],
        }
    return arrays, summary, figures, tables
