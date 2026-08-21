import numpy as np
import pytest

from src.publication.global_sweep import (
    plot_soft_occupancy,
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
