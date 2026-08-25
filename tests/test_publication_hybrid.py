import numpy as np

from src.publication.hybrid import (
    BASE_GRID_METRICS,
    FEASIBLE_GRID_METRICS,
    FEASIBLE_TIME_SERIES_METRICS,
    GRID_METRICS,
    TIME_SERIES_METRICS,
    KCBSObservation,
    _canonical_grid_sources,
    cumulative_unitaries,
    evaluate_kcbs_state,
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

    assert set(grid).isdisjoint(FEASIBLE_GRID_METRICS)
    for name in BASE_GRID_METRICS:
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


def test_feasible_grid_retains_lean_reviewer_diagnostics():
    theta = np.linspace(0.0, np.pi, 3)
    phi = np.linspace(-np.pi, np.pi, 3)
    settings = KCBSSettings(
        constraint_policy="feasible_slsqp",
        n_trials=2,
        maximum_trials=5,
        score_kind="raw",
        clip_beta=False,
        max_adjacent_overlap=None,
    )
    grid = hybrid_grid(
        U_qkt(0.5, 0.1, 1),
        theta,
        phi,
        n_steps=2,
        kcbs=settings,
        seed=23,
        workers=1,
        store_time_series=True,
        progress=False,
    )

    for name in FEASIBLE_TIME_SERIES_METRICS:
        assert grid[name].shape == (3, 3, 2)
    assert np.all(grid["valid_mask"])
    assert np.nanmax(grid["feasible_adjacent_overlaps"]) < 1e-10
    assert np.nanmax(grid["replication_spreads"]) <= 1e-8
    assert np.all(np.isfinite(grid["hybrid_initializer_raw"]))
    assert np.all(np.isfinite(grid["hybrid_initializer_penalized"]))
    assert np.all(np.isfinite(grid["feasible_scores"]))
    assert np.all(np.isfinite(grid["hybrid_mean"]))


def test_best_feasible_fixed5_masks_only_the_incomplete_trajectory(monkeypatch):
    calls = 0

    def fake_evaluation(_rho, _settings, *, seed, x0=None):
        del seed, x0
        nonlocal calls
        accepted_starts = 1 if calls == 0 else (0 if calls == 1 else 5)
        valid = accepted_starts > 0
        calls += 1
        return KCBSObservation(
            score=2.1 if valid else np.nan,
            beta=0.2 if valid else np.nan,
            raw_value=2.05,
            penalized_value=2.04,
            penalty=0.01,
            max_adjacent_overlap=1e-13 if valid else np.nan,
            initializer_max_adjacent_overlap=1e-4,
            n_success=5,
            accepted_starts=accepted_starts,
            refinement_successes=accepted_starts,
            starts_attempted=5,
            valid=valid,
            params=None,
            feasible_adjacent_overlap=1e-13 if valid else np.nan,
            replication_spread=np.nan,
            best_minus_second_best_score_gap=(
                1e-4 if accepted_starts >= 2 else np.nan
            ),
        )

    monkeypatch.setattr("src.publication.hybrid.evaluate_kcbs_state", fake_evaluation)
    settings = KCBSSettings(
        constraint_policy="feasible_slsqp",
        selection_rule="best_feasible_fixed5",
        n_trials=5,
        maximum_trials=5,
        score_kind="raw",
        clip_beta=False,
        max_adjacent_overlap=None,
    )
    grid = hybrid_grid(
        U_qkt(0.5, 0.1, 1),
        np.linspace(0.0, np.pi, 3),
        np.linspace(-np.pi, np.pi, 3),
        n_steps=2,
        kcbs=settings,
        seed=23,
        workers=1,
        store_time_series=True,
        progress=False,
    )

    assert np.count_nonzero(~grid["trajectory_valid_mask"]) == 3
    assert np.any(grid["trajectory_valid_mask"])
    np.testing.assert_array_equal(grid["valid_mask"][0, 0], [True, False])
    assert np.all(np.isnan(grid["hybrid_mean"][0]))
    assert np.any(np.isfinite(grid["hybrid_mean"][1:]))
    assert int(grid["state_time_points_with_no_accepted_start"]) == 1
    assert int(
        grid["state_time_points_with_fewer_than_two_accepted_starts"]
    ) == 2
    assert grid["best_minus_second_best_score_gap_median"] == 1e-4
    for dense_restart_name in (
        "optimizer_successes",
        "starts_attempted",
        "accepted_starts",
        "refinement_successes",
        "replication_spreads",
    ):
        assert dense_restart_name not in grid


def test_invalid_candidate_does_not_expose_a_feasible_score():
    settings = KCBSSettings(
        constraint_policy="feasible_slsqp",
        n_trials=1,
        maximum_trials=1,
        minimum_replicates=2,
        score_kind="raw",
        clip_beta=False,
        max_adjacent_overlap=None,
    )

    observation = evaluate_kcbs_state(np.eye(3) / 3.0, settings, seed=31)

    assert observation.valid is False
    assert np.isnan(observation.score)
    assert np.isnan(observation.feasible_adjacent_overlap)


def test_feasible_grid_matches_between_serial_and_process_workers():
    theta = np.linspace(0.0, np.pi, 3)
    phi = np.linspace(-np.pi, np.pi, 3)
    settings = KCBSSettings(
        constraint_policy="feasible_slsqp",
        n_trials=2,
        maximum_trials=5,
        score_kind="raw",
        clip_beta=False,
        max_adjacent_overlap=None,
    )
    kwargs = dict(
        unitary=U_qkt(0.5, 2.5, 1),
        theta=theta,
        phi=phi,
        n_steps=2,
        kcbs=settings,
        seed=29,
        store_time_series=True,
        progress=False,
    )
    serial = hybrid_grid(**kwargs, workers=1)
    parallel = hybrid_grid(**kwargs, workers=2)
    assert serial.keys() == parallel.keys()
    for name in serial:
        if np.issubdtype(serial[name].dtype, np.floating):
            np.testing.assert_allclose(
                serial[name],
                parallel[name],
                rtol=0.0,
                atol=1e-10,
                equal_nan=True,
            )
        else:
            np.testing.assert_array_equal(serial[name], parallel[name])
