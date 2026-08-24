import numpy as np
import pytest
import yaml

import src.publication.replot as replot
from src.publication.replot import figures_from_saved, plot_results


def _write_saved_config(path, payload):
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def test_replot_hybrid_bundle_from_explicit_saved_config(tmp_path):
    theta = np.linspace(0.0, np.pi, 3)
    phi = np.linspace(-np.pi, np.pi, 4)
    np.savez(
        tmp_path / "data.npz",
        theta=theta,
        phi=phi,
        hybrid_mean=np.outer(np.sin(theta), np.cos(phi) ** 2),
    )
    _write_saved_config(
        tmp_path / "config.yaml",
        {
            "experiment": "hybrid_phase_space",
            "figure_name": "figure_2d",
            "plot_formats": ["pdf"],
            "parameters": {},
        },
    )
    original = tmp_path / "figure_2d.png"
    original.write_bytes(b"old figure")

    outputs = plot_results(tmp_path, formats=["png"])

    assert outputs == [tmp_path / "figure_2d.png"]
    assert outputs[0].is_file()
    assert outputs[0].read_bytes() != b"old figure"


def test_replot_classical_bundle_uses_saved_style(tmp_path, monkeypatch):
    np.savez(
        tmp_path / "data.npz",
        theta_trajectories=np.zeros((2, 3)),
        phi_trajectories=np.zeros((2, 3)),
    )
    _write_saved_config(
        tmp_path / "config.yaml",
        {
            "experiment": "classical_phase_space",
            "figure_name": "figure_2a",
            "parameters": {"marker_size": 1.5, "marker_alpha": 0.4},
        },
    )
    captured = {}
    original_plot = replot.plot_classical_portrait

    def capture_style(theta, phi, **kwargs):
        captured.update(kwargs)
        return original_plot(theta, phi, **kwargs)

    monkeypatch.setattr(replot, "plot_classical_portrait", capture_style)

    outputs = plot_results(tmp_path, formats=["png"])

    assert outputs == [tmp_path / "figure_2a.png"]
    assert captured == {"marker_size": 1.5, "marker_alpha": 0.4}


def test_replot_negative_controls_uses_names_from_config(tmp_path):
    theta = np.linspace(0.0, np.pi, 3)
    phi = np.linspace(-np.pi, np.pi, 4)
    field = np.outer(np.sin(theta), np.cos(phi) ** 2)
    np.savez(
        tmp_path / "data.npz",
        theta=theta,
        phi=phi,
        twist_only_hybrid_mean=field,
        commuting_hybrid_mean=field / 2.0,
    )
    _write_saved_config(
        tmp_path / "config.yaml",
        {
            "experiment": "negative_controls",
            "parameters": {"controls": ["twist_only", "commuting"]},
        },
    )

    outputs = plot_results(tmp_path, formats=["png"])

    assert outputs == [tmp_path / "controls.png"]
    assert outputs[0].is_file()


def test_replot_candidate_validation_produces_both_paired_plots(tmp_path):
    theta = np.linspace(0.0, np.pi, 3)
    phi = np.linspace(-np.pi, np.pi, 4)
    field = np.outer(np.sin(theta), np.cos(phi) ** 2)
    arrays = {"theta": theta, "phi": phi}
    for label in ("0p1", "2p5"):
        arrays[f"kappa_{label}_hybrid_penalty_gate_raw"] = field
        arrays[f"kappa_{label}_hybrid_mean"] = field + 0.01
        arrays[f"kappa_{label}_initializer_gate_valid_fraction"] = np.ones_like(
            field
        )
    np.savez(tmp_path / "data.npz", **arrays)
    _write_saved_config(
        tmp_path / "config.yaml",
        {
            "experiment": "kcbs_candidate_validation",
            "parameters": {"kappas": [0.1, 2.5]},
        },
    )

    outputs = plot_results(tmp_path, formats=["png"])

    assert outputs == [
        tmp_path / "penalty_vs_feasible_kappa_0p1.png",
        tmp_path / "penalty_vs_feasible_kappa_2p5.png",
    ]


def test_replot_requires_an_explicit_known_experiment():
    with pytest.raises(ValueError, match="unknown experiment"):
        figures_from_saved({"experiment": "mystery", "parameters": {}}, {})
