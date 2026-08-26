from pathlib import Path

import numpy as np
import pytest

from src.publication.analysis import comparison_statistics
from src.publication.io import file_sha256


REFERENCE_DATA = (
    Path(__file__).resolve().parents[2]
    / "reference/submitted_2026_05/data/submitted_hybrid_ftle_kappa_2p5.npz"
)
REFERENCE_SHA256 = "68f3347072f1aa408e2891a08edf60078d61909bb31091e2254eb05596afadd8"


@pytest.mark.validation
def test_archived_fields_recover_submitted_rounded_statistics():
    assert file_sha256(REFERENCE_DATA) == REFERENCE_SHA256
    with np.load(REFERENCE_DATA, allow_pickle=False) as data:
        assert data["hybrid_mean"].shape == (200, 200)
        assert data["ftle"].shape == (200, 200)
        result = comparison_statistics(
            data["ftle"], data["hybrid_mean"]
        )

    assert result["spearman_rho"] == pytest.approx(0.53, abs=0.005)
    assert result["cohens_d"] == pytest.approx(1.12, abs=0.005)
    assert 0.70 <= result["agreement_fraction"] <= 0.71
    assert result["hybrid_mean"] == pytest.approx(0.146, abs=0.001)
    assert result["fraction_above_0p1"] == pytest.approx(0.77, abs=0.01)
