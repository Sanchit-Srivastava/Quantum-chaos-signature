from types import SimpleNamespace

import numpy as np
import pytest

from src.publication.global_sweep import (
    plot_soft_occupancy,
    run_global,
    sample_coherent_directions,
    soft_occupancy_sweep,
    soft_weight,
)
from src.publication.metrics import KCBSSettings


def test_coherent_direction_sampling_is_seeded_and_rotation_invariant():
    theta_a, phi_a = sample_coherent_directions(20_000, seed=8)
    theta_b, phi_b = sample_coherent_directions(20_000, seed=8)
    np.testing.assert_array_equal(theta_a, theta_b)
    np.testing.assert_array_equal(phi_a, phi_b)
    assert abs(float(np.mean(np.cos(theta_a)))) < 0.02
    assert np.all((-np.pi <= phi_a) & (phi_a <= np.pi))


def test_soft_weight_is_centered_at_the_requested_offset():
    assert soft_weight(2.01, threshold_offset=0.01, width=0.05) == pytest.approx(0.5)
    assert soft_weight(1.0, threshold_offset=0.01, width=0.05) < 1e-8
    assert soft_weight(3.0, threshold_offset=0.01, width=0.05) > 1.0 - 1e-8


def test_tiny_global_sweep_is_repeatable():
    settings = KCBSSettings(
        n_trials=1,
        score_kind="penalized",
        max_adjacent_overlap=None,
    )
    kwargs = dict(
        p=0.5,
        kappas=[0.1, 0.2],
        n_steps=1,
        n_samples=2,
        kcbs=settings,
        seed=91,
        workers=1,
        common_samples=True,
        progress=False,
    )
    first = soft_occupancy_sweep(**kwargs)
    second = soft_occupancy_sweep(**kwargs)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    assert first["sample_theta"].shape == (2, 2)
    assert first["sample_phi"].shape == (2, 2)
    assert first["raw_scores"].shape == (2, 2, 1)
    assert first["penalized_scores"].shape == (2, 2, 1)
    assert first["adjacent_overlaps"].shape == (2, 2, 1)
    assert first["valid_mask"].dtype == bool
    scaled = (first["penalized_scores"] - 2.01) / 0.05
    weights = 1.0 / (1.0 + np.exp(-scaled))
    weights[~first["valid_mask"]] = np.nan
    np.testing.assert_allclose(
        np.nanmean(weights, axis=-1), first["state_means"], rtol=1e-5
    )
    np.testing.assert_allclose(
        np.nanmean(first["state_means"], axis=-1),
        first["soft_occupancy"],
        rtol=1e-5,
    )


def test_feasible_sweep_saves_selected_scores_and_excludes_incomplete_states(
    monkeypatch,
):
    observations = (
        (2.20, 1.20, True),
        (np.nan, 1.30, False),
        (2.02, 1.40, True),
        (2.12, 1.50, True),
    )
    call_index = 0

    def fake_evaluation(_rho, _settings, *, seed, x0=None):
        del seed, x0
        nonlocal call_index
        score, initializer_raw, valid = observations[
            call_index % len(observations)
        ]
        call_index += 1
        overlap = 1.0e-13 if valid else np.nan
        return SimpleNamespace(
            score=score,
            raw_value=initializer_raw,
            penalized_value=initializer_raw - 0.01,
            penalty=0.01,
            max_adjacent_overlap=overlap,
            n_success=5,
            valid=valid,
            params=None,
        )

    monkeypatch.setattr(
        "src.publication.global_sweep.evaluate_kcbs_state", fake_evaluation
    )
    settings = KCBSSettings(
        constraint_policy="feasible_slsqp",
        selection_rule="best_feasible_fixed5",
        n_trials=5,
        maximum_trials=5,
        score_kind="raw",
        clip_beta=False,
        max_adjacent_overlap=None,
        warm_start=False,
    )
    kwargs = dict(
        p=0.5,
        kappas=[0.1],
        n_steps=2,
        n_samples=2,
        kcbs=settings,
        seed=91,
        workers=1,
        common_samples=False,
        progress=False,
    )

    default = soft_occupancy_sweep(**kwargs)
    alternative = soft_occupancy_sweep(
        **kwargs, threshold_offset=0.02, width=0.10
    )

    np.testing.assert_allclose(
        default["reportable_scores"],
        np.array([[[2.20, np.nan], [2.02, 2.12]]]),
        equal_nan=True,
    )
    np.testing.assert_allclose(
        default["raw_scores"],
        np.array([[[1.20, 1.30], [1.40, 1.50]]]),
    )
    assert default["reportable_scores"].dtype == np.float64
    np.testing.assert_array_equal(
        default["trajectory_valid_mask"], [[False, True]]
    )
    np.testing.assert_array_equal(default["valid_trajectory_counts"], [1])
    np.testing.assert_array_equal(default["masked_trajectory_counts"], [1])
    assert np.isnan(default["state_means"][0, 0])

    default_complete_mean = np.mean(
        [
            soft_weight(2.02, threshold_offset=0.01, width=0.05),
            soft_weight(2.12, threshold_offset=0.01, width=0.05),
        ]
    )
    assert default["state_means"][0, 1] == pytest.approx(default_complete_mean)
    assert default["soft_occupancy"][0] == pytest.approx(default_complete_mean)

    reweighted = np.full_like(default["reportable_scores"], np.nan)
    for index in np.ndindex(reweighted.shape):
        if default["valid_mask"][index]:
            reweighted[index] = soft_weight(
                default["reportable_scores"][index],
                threshold_offset=0.02,
                width=0.10,
            )
    complete_means = np.mean(
        reweighted[default["trajectory_valid_mask"]], axis=-1
    )
    assert alternative["soft_occupancy"][0] == pytest.approx(
        float(np.mean(complete_means))
    )


def test_global_runner_accepts_only_the_approved_feasible_selection(monkeypatch):
    def fake_sweep(*_args, **_kwargs):
        return {
            "soft_occupancy": np.array([0.25, 0.30]),
            "stderr": np.array([0.01, 0.01]),
            "optimizer_valid_fraction": np.array([1.0, 0.5]),
            "valid_trajectory_counts": np.array([2, 1], dtype=np.int32),
            "masked_trajectory_counts": np.array([0, 1], dtype=np.int32),
            "trajectory_valid_fractions": np.array([1.0, 0.5]),
        }

    monkeypatch.setattr(
        "src.publication.global_sweep.soft_occupancy_sweep", fake_sweep
    )
    config = {
        "experiment": "global_soft_occupancy",
        "require_complete_optimization": False,
        "parameters": {
            "p": 0.5,
            "kappa_min": 0.1,
            "kappa_max": 0.2,
            "n_kappa": 2,
            "n_steps": 1,
            "n_samples": 2,
            "soft_threshold_offset": 0.01,
            "soft_width": 0.05,
            "common_samples": False,
            "kcbs": {
                "constraint_policy": "feasible_slsqp",
                "selection_rule": "best_feasible_fixed5",
                "n_trials": 5,
                "maximum_trials": 5,
                "clip_beta": False,
            },
        },
    }

    arrays, summary, figures, tables = run_global(config, seed=123, workers=8)
    try:
        assert arrays["valid_trajectory_counts"].tolist() == [2, 1]
        assert summary["paper_quality_status"] == "complete"
        assert summary["saved_score_arrays"]["initializer_raw"] == "raw_scores"
        assert "retry_block_size" not in summary["kcbs_settings"]
        assert "replication_tolerance" not in summary["kcbs_settings"]
        assert summary["trajectory_validity"]["masked_trajectories"] == 1
        np.testing.assert_array_equal(
            tables["curve"]["valid_trajectory_count"], [2, 1]
        )
    finally:
        import matplotlib.pyplot as plt

        for figure in figures.values():
            plt.close(figure)

    rejected = dict(config)
    rejected["parameters"] = dict(config["parameters"])
    rejected["parameters"]["kcbs"] = dict(config["parameters"]["kcbs"])
    rejected["parameters"]["kcbs"].update(
        {
            "selection_rule": "replicated_best",
            "n_trials": 2,
            "maximum_trials": 5,
        }
    )
    with pytest.raises(ValueError, match="best_feasible_fixed5"):
        run_global(rejected, seed=123, workers=8)


def test_global_plot_matches_submitted_style():
    import matplotlib.pyplot as plt

    kappas = np.array([0.1, 2.1, np.pi, 4.0])
    values = np.array([0.31, 0.28, 0.25, 0.27])
    figure = plot_soft_occupancy(kappas, values, np.full(4, 0.01))
    try:
        axis = figure.axes[0]
        assert axis.get_ylabel() == "KCBS violations"
        guides = [
            line
            for line in axis.lines
            if line.get_linestyle() == ":" and line.get_color() == "red"
        ]
        assert [float(line.get_xdata()[0]) for line in guides] == pytest.approx(
            [2.1, np.pi]
        )
        assert axis.get_ylim() != pytest.approx((0.0, 1.0))
    finally:
        plt.close(figure)
