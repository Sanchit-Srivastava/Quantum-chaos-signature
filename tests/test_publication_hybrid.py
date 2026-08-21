import numpy as np

from src.publication.hybrid import (
    GRID_METRICS,
    TIME_SERIES_METRICS,
    _canonical_grid_sources,
    cumulative_unitaries,
    hybrid_grid,
)
from src.publication.metrics import HybridSettings, KCBSSettings
from src.systems.qkt.unitary import U_qkt


def test_cumulative_unitaries_start_at_first_step():
    unitary = np.diag([1.0, 1.0j, -1.0]).astype(complex)
    powers = cumulative_unitaries(unitary, 3)
    np.testing.assert_allclose(powers[0], unitary)
    np.testing.assert_allclose(powers[1], unitary @ unitary)
    np.testing.assert_allclose(powers[2], unitary @ unitary @ unitary)


def test_spherical_grid_deduplicates_poles_and_periodic_seam():
    theta = np.linspace(0.0, np.pi, 4)
    phi = np.linspace(-np.pi, np.pi, 5)
    sources, targets = _canonical_grid_sources(theta, phi, True)

    assert len(sources) == 2 + 2 * 4
    assert targets[(0, 0)] == [(0, j) for j in range(phi.size)]
    assert targets[(3, 0)] == [(3, j) for j in range(phi.size)]
    assert (1, 4) in targets[(1, 0)]


def test_hybrid_grid_is_exactly_invariant_at_duplicate_coordinates():
    theta = np.linspace(0.0, np.pi, 3)
    phi = np.linspace(-np.pi, np.pi, 3)
    grid = hybrid_grid(
        U_qkt(0.5, 0.1, 1),
        theta,
        phi,
        n_steps=2,
        kcbs=KCBSSettings(
            n_trials=1,
            score_kind="penalized",
            max_adjacent_overlap=None,
        ),
        temporal=HybridSettings(),
        seed=17,
        workers=1,
        deduplicate_sphere=True,
        store_time_series=True,
        progress=False,
    )

    for name in GRID_METRICS:
        np.testing.assert_array_equal(grid[name][0], np.repeat(grid[name][0, 0], 3))
        np.testing.assert_array_equal(grid[name][-1], np.repeat(grid[name][-1, 0], 3))
        np.testing.assert_array_equal(grid[name][1, 0], grid[name][1, -1])
    for name in TIME_SERIES_METRICS:
        assert grid[name].shape == (3, 3, 2)
        pole_series = np.repeat(grid[name][0:1, 0], 3, axis=0)
        np.testing.assert_array_equal(grid[name][0], pole_series)
        np.testing.assert_array_equal(grid[name][1, 0], grid[name][1, -1])
    expected_beta = np.clip(
        (grid["penalized_scores"] - 2.0) / (np.sqrt(5.0) - 2.0), 0.0, 1.0
    )
    expected_beta[~grid["valid_mask"]] = np.nan
    np.testing.assert_allclose(
        grid["beta_series"], expected_beta, rtol=1e-5, atol=5e-7
    )
