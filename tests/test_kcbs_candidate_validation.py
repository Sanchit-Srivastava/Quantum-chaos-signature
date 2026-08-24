import numpy as np

from src.publication.candidate_validation import _compare_grids


def test_serial_process_comparison_uses_a_numerical_tolerance():
    serial = {
        "scores": np.array([2.0, np.nan]),
        "valid": np.array([True, False]),
        "starts": np.array([5, 5], dtype=np.int16),
    }
    process = {
        "scores": np.array([2.0 + 5e-11, np.nan]),
        "valid": np.array([True, False]),
        "starts": np.array([5, 5], dtype=np.int16),
    }

    within = _compare_grids(serial, process, tolerance=1e-10)
    assert within["passed"]
    np.testing.assert_allclose(
        within["maximum_absolute_difference"], 5e-11, rtol=0.0, atol=1e-15
    )

    process["scores"][0] = 2.0 + 2e-10
    outside = _compare_grids(serial, process, tolerance=1e-10)
    assert outside["passed"] is False
    assert outside["mismatched_fields"] == ["scores"]
