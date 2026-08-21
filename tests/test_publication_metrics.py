import numpy as np
import pytest

from src.publication.metrics import (
    HybridSettings,
    derive_seed,
    hybrid_components,
    normalized_violation,
    temporal_regularity,
)


def test_derive_seed_is_stable_and_indexed():
    assert derive_seed(42, 3, 7) == derive_seed(42, 3, 7)
    assert derive_seed(42, 3, 7) != derive_seed(42, 3, 8)


def test_normalized_violation_separates_threshold_from_normalization():
    assert normalized_violation(2.0) == 0.0
    assert normalized_violation(2.01, threshold_offset=0.02) == 0.0
    assert normalized_violation(np.sqrt(5.0)) == pytest.approx(1.0)
    assert normalized_violation(np.sqrt(5.0) + 0.01, clip=True) == 1.0
    assert normalized_violation(np.sqrt(5.0) + 0.01, clip=False) > 1.0


def test_pair_detector_identifies_repeated_pairs():
    beta = np.array([0.2, 0.2, 0.8, 0.8, 0.2, 0.2])
    result = temporal_regularity(beta, HybridSettings())
    assert result["pair_strength"] == pytest.approx(1.0)
    assert result["regularity"] == pytest.approx(1.0)
    assert result["irregularity"] == pytest.approx(0.0)


def test_alternation_detector_requires_large_mean_step():
    beta = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    result = temporal_regularity(beta, HybridSettings(alt_threshold=0.5))
    assert result["alt_strength"] == pytest.approx(1.0)
    assert result["regularity"] == pytest.approx(1.0)


def test_hybrid_components_use_mean_for_submitted_score():
    beta = np.array([0.0, 0.2, 0.5, 0.9])
    returns = np.array([0.8, 0.6, 0.4, 0.2])
    result = hybrid_components(beta, returns)
    expected = result["return_decay"] * np.mean(beta) * result["irregularity"]
    assert result["hybrid_mean"] == pytest.approx(expected)
    assert result["hybrid_std"] != pytest.approx(result["hybrid_mean"])


def test_hybrid_components_do_not_silently_fill_missing_optimizations():
    result = hybrid_components(
        np.array([0.1, np.nan, 0.3]),
        np.array([0.9, 0.8, 0.7]),
    )
    assert np.isnan(result["hybrid_mean"])
    assert np.isnan(result["regularity"])
