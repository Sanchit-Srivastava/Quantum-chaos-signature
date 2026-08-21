import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml

from src.publication.analysis import run_ftle
from src.publication.controls import run_controls
from src.publication.metrics import require_complete_optimization
from src.publication.runner import run_publication_config


def _write_config(path, payload):
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _classical_config(output):
    return {
        "profile": "submitted_2026_05",
        "experiment": "classical_phase_space",
        "seed": 42,
        "workers": 1,
        "output_dir": str(output),
        "plot_formats": ["png"],
        "figure_name": "figure_2a",
        "parameters": {
            "p": 0.5,
            "kappa": 0.1,
            "grid_size": 3,
            "n_steps": 2,
        },
    }


def test_classical_runner_writes_plain_result_files(tmp_path):
    config = _write_config(
        tmp_path / "classical.yaml", _classical_config(tmp_path / "ignored")
    )
    output = tmp_path / "result"

    returned = run_publication_config(config, output_dir=output, workers=2)

    assert returned == output.resolve()
    assert sorted(path.name for path in output.iterdir()) == [
        "config.yaml",
        "data.npz",
        "figure_2a.png",
        "summary.json",
        "trajectories.csv",
    ]
    effective = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
    assert effective["workers"] == 2
    assert effective["output_dir"] == str(output.resolve())
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["initial_conditions"] == 9
    assert summary["points_plotted"] == 27
    with np.load(output / "data.npz", allow_pickle=False) as data:
        assert data["theta_trajectories"].shape == (9, 3)
        assert data["phi_trajectories"].shape == (9, 3)
    table = np.genfromtxt(output / "trajectories.csv", delimiter=",", names=True)
    assert table.shape == (27,)
    assert table.dtype.names == ("trajectory", "time", "theta", "phi")


def test_runner_requires_explicit_overwrite_and_preserves_unknown_files(tmp_path):
    output = tmp_path / "result"
    config = _write_config(tmp_path / "classical.yaml", _classical_config(output))
    run_publication_config(config)

    with pytest.raises(FileExistsError, match="not empty"):
        run_publication_config(config)

    run_publication_config(config, workers=3, overwrite=True)
    effective = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
    assert effective["workers"] == 3

    note = output / "notes.txt"
    note.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError, match="not created by this workflow"):
        run_publication_config(config, overwrite=True)
    assert note.read_text(encoding="utf-8") == "keep"


def test_runner_refuses_a_source_directory_as_output(tmp_path):
    config = _write_config(
        tmp_path / "classical.yaml", _classical_config(tmp_path / "ignored")
    )
    with pytest.raises(ValueError, match="must be in results"):
        run_publication_config(config, output_dir="src/publication")


def _hybrid_input(tmp_path):
    theta = np.array([0.2, 1.2])
    phi = np.array([-1.0, 1.0])
    hybrid = np.array([[0.01, 0.1], [0.6, 0.8]])
    beta = np.array(
        [
            [[0.0, 0.1, 0.2, 0.3], [0.2, 0.8, 0.1, 0.9]],
            [[0.1, 0.1, 0.7, 0.7], [0.9, 0.2, 0.8, 0.1]],
        ]
    )
    path = tmp_path / "hybrid.npz"
    np.savez(
        path,
        theta=theta,
        phi=phi,
        hybrid_mean=hybrid,
        beta_series=beta,
        return_decay=np.array([[0.2, 0.4], [0.7, 0.9]]),
        p=0.5,
        kappa=2.5,
        n_steps=4,
    )
    return path, theta, phi


def _ftle_config(hybrid_path):
    return {
        "experiment": "ftle_comparison",
        "inputs": {"hybrid_data": str(hybrid_path)},
        "parameters": {
            "p": 0.5,
            "kappa": 2.5,
            "hybrid_n_steps": 4,
            "n_steps": 10,
            "transient": 2,
            "ftle_threshold": 0.15,
            "project_initial_tangent": False,
            "sensitivity_thresholds": [0.15],
            "detector_tau_values": [0.075, 0.1],
            "detector_eta_values": [0.4, 0.6],
        },
    }


def test_ftle_runner_checks_input_and_records_detector_sensitivity(
    tmp_path, monkeypatch
):
    hybrid_path, theta, phi = _hybrid_input(tmp_path)
    ftle = np.array([[0.01, 0.2], [0.02, 0.3]])

    def fake_ftle_grid(**kwargs):
        assert kwargs["p"] == 0.5
        assert kwargs["kappa"] == 2.5
        assert kwargs["workers"] == 2
        return theta, phi, ftle

    monkeypatch.setattr("src.classical.ftle.ftle_grid", fake_ftle_grid)
    arrays, summary, figures, tables = run_ftle(
        _ftle_config(hybrid_path), seed=42, workers=2
    )
    try:
        assert arrays["hybrid_n_steps"] == 4
        assert arrays["detector_spearman_rho"].shape == (2, 2)
        assert arrays["detector_cohens_d"].shape == (2, 2)
        assert "beta_series" not in arrays
        assert "return_decay" not in arrays
        assert "detector_sensitivity" in summary
        assert set(figures) == {"figure_3", "figure_4"}
        assert set(tables) == {
            "comparison",
            "threshold_sensitivity",
            "detector_sensitivity",
        }
    finally:
        for figure in figures.values():
            plt.close(figure)


def test_ftle_runner_rejects_mismatched_dynamics_metadata(tmp_path):
    hybrid_path, _, _ = _hybrid_input(tmp_path)
    config = _ftle_config(hybrid_path)
    config["parameters"]["kappa"] = 0.1

    with pytest.raises(ValueError, match="kappa mismatch"):
        run_ftle(config, seed=42, workers=1)


def test_ftle_runner_rejects_a_computed_grid_mismatch(tmp_path, monkeypatch):
    hybrid_path, theta, phi = _hybrid_input(tmp_path)

    def shifted_grid(**kwargs):
        del kwargs
        return theta, phi + 0.01, np.ones((2, 2))

    monkeypatch.setattr("src.classical.ftle.ftle_grid", shifted_grid)
    with pytest.raises(ValueError, match="computed FTLE grid"):
        run_ftle(_ftle_config(hybrid_path), seed=42, workers=1)


def test_control_runner_rejects_mismatched_chained_metadata(tmp_path):
    comparison_path = tmp_path / "comparison.npz"
    theta = np.array([0.2, 1.2])
    phi = np.array([-1.0, 1.0])
    np.savez(
        comparison_path,
        theta=theta,
        phi=phi,
        ftle=np.array([[0.01, 0.02], [0.2, 0.3]]),
        hybrid_mean=np.array([[0.01, 0.1], [0.6, 0.8]]),
        p=0.5,
        kappa=2.5,
        hybrid_n_steps=4,
        ftle_n_steps=10,
        ftle_transient=2,
        project_initial_tangent=False,
    )
    config = {
        "experiment": "negative_controls",
        "inputs": {"comparison_data": str(comparison_path)},
        "parameters": {"p": 0.5, "kappa": 2.5, "n_steps": 3},
    }
    with pytest.raises(ValueError, match="n_steps does not match"):
        run_controls(config, seed=42, workers=1)

    config["parameters"].update({"n_steps": 4, "ftle_n_steps": 11})
    with pytest.raises(ValueError, match="FTLE n_steps mismatch"):
        run_controls(config, seed=42, workers=1)


def test_complete_optimization_guard_rejects_missing_values():
    with pytest.raises(RuntimeError, match="minimum valid fraction"):
        require_complete_optimization(
            "test field",
            np.array([1.0, 0.75]),
            {"score": np.array([0.1, 0.2])},
        )
    with pytest.raises(RuntimeError, match="nonfinite values.*score"):
        require_complete_optimization(
            "test field",
            np.ones(2),
            {"score": np.array([0.1, np.nan])},
        )
