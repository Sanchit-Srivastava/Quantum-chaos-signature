import numpy as np
import pytest

from src.publication.analysis import (
    agreement_categories,
    cohens_d,
    comparison_statistics,
    detector_sensitivity,
    threshold_sensitivity,
)


def test_cohens_d_uses_chaotic_minus_regular_sign():
    chaotic = np.array([2.0, 3.0, 4.0])
    regular = np.array([0.0, 1.0, 2.0])
    assert cohens_d(chaotic, regular) > 0
    assert cohens_d(regular, chaotic) < 0


def test_agreement_categories_and_statistics():
    ftle = np.array([[0.01, 0.02], [0.08, 0.09]])
    hybrid = np.array([[0.0, 0.1], [0.8, 0.9]])
    categories, agreement, median = agreement_categories(ftle, hybrid)
    np.testing.assert_array_equal(categories, [[0, 0], [1, 1]])
    assert agreement == 1.0
    assert median == pytest.approx(0.45)

    result = comparison_statistics(ftle, hybrid)
    assert result["spearman_rho"] == pytest.approx(1.0)
    assert result["cohens_d"] > 0
    assert result["agreement_fraction"] == 1.0


def test_threshold_sensitivity_preserves_requested_grid():
    ftle = np.arange(9, dtype=float).reshape(3, 3) / 100.0
    hybrid = ftle**2
    result = threshold_sensitivity(ftle, hybrid, [0.03, 0.05, 0.07])
    np.testing.assert_array_equal(result["ftle_thresholds"], [0.03, 0.05, 0.07])
    assert result["cohens_d"].shape == (3,)
    assert result["agreement_fraction"].shape == (3,)


def test_detector_sensitivity_reuses_beta_series():
    beta = np.array(
        [
            [[0.1, 0.1, 0.5, 0.5], [0.0, 0.2, 0.5, 0.9]],
            [[0.2, 0.7, 0.1, 0.8], [0.0, 0.4, 0.2, 0.7]],
        ]
    )
    decay = np.array([[0.2, 0.4], [0.7, 0.9]])
    ftle = np.array([[0.01, 0.03], [0.07, 0.1]])
    result = detector_sensitivity(
        beta,
        decay,
        ftle,
        tau_values=[0.075, 0.1],
        eta_values=[0.4, 0.6],
    )
    assert result["spearman_rho"].shape == (2, 2)
    assert result["cohens_d"].shape == (2, 2)
