from pathlib import Path

import pytest

from src.publication.io import file_sha256


REFERENCE_ROOT = Path(__file__).resolve().parents[2] / "reference/submitted_2026_05"
EXPECTED_HASHES = {
    "data/submitted_hybrid_kappa_0p1.npz":
        "c7acbac58e3b2c0551063c2ecb321a4eb50958ddc12068afdd881b8af02dd48a",
    "data/submitted_hybrid_ftle_kappa_2p5.npz":
        "68f3347072f1aa408e2891a08edf60078d61909bb31091e2254eb05596afadd8",
    "figures/figure_1_global.pdf":
        "33847fe3a550d7f4c07d36cb65eed6a6472864fe3c6dadd50b224892cc1c93e5",
    "figures/figure_2a_classical_kappa_0p1.png":
        "ac4fa4f27f1ec39ade0e89f353b63fc849fcbe2385f318be96ec68701c0c6f31",
    "figures/figure_2b_hybrid_kappa_0p1.pdf":
        "2b8b52de8c49201b40dd0fab0c2740bcf009789f9bda044df0efe5c1d7a68683",
    "figures/figure_2c_classical_kappa_2p5.png":
        "51f317345633e7d89f749f093159726dcf1069cdbc301cbce2b1371f0968384c",
    "figures/figure_2d_hybrid_kappa_2p5.pdf":
        "0a25569599f7f3dd001abf5a25b533d851668e41e9aff1b1a64a1ecb8268440e",
    "figures/figure_3_ftle_comparison.png":
        "0d53b8b51e8185cc32fa00fb419daaa8d4b7f54be10f4b9e4fdc6d34bd4720f1",
    "figures/figure_4_hybrid_distributions.png":
        "c0a41c089a494dbff666a685ccd8ddb4e9d3500e052078565b2ce6b64c4ed20c",
}


@pytest.mark.validation
def test_submitted_reference_files_match_recorded_hashes():
    for relative_path, expected_hash in EXPECTED_HASHES.items():
        path = REFERENCE_ROOT / relative_path
        assert path.is_file(), f"missing submitted reference file: {relative_path}"
        assert file_sha256(path) == expected_hash
