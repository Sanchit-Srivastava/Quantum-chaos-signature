import numpy as np

from src.publication.validation import validate_evolved_states, validate_known_states


def test_known_state_validation_reports_raw_scores_and_start_counts():
    result = validate_known_states(trials_per_state=5, seed=5)
    assert result["total_trials"] == 20
    assert result["total_success"] <= result["total_trials"]
    states = result["states"]
    for name in ("cartesian_x", "cartesian_y", "cartesian_z"):
        assert states[name]["raw_value"] > 2.2
        assert states[name]["max_adjacent_overlap"] < 1e-3
    np.testing.assert_allclose(
        states["maximally_mixed"]["raw_value"], 5.0 / 3.0, atol=1e-12
    )


def test_tiny_evolved_state_validation_is_seeded():
    first = validate_evolved_states(n_states=2, max_time=3, n_trials=1, seed=11)
    second = validate_evolved_states(n_states=2, max_time=3, n_trials=1, seed=11)
    for key in (
        "theta",
        "phi",
        "times",
        "raw_values",
        "penalized_values",
        "max_adjacent_overlaps",
        "orthogonality_residuals",
        "successful_starts",
    ):
        np.testing.assert_array_equal(first[key], second[key])
