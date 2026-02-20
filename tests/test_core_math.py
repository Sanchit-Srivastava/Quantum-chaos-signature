"""
Unit tests for the core.math module.

Tests mathematical utilities.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


def test_math_tools_module():
    """Test the math tools module."""
    from src.core.math.tools import normalize, commutator, get_angles, random_angles

    # Test normalize function
    import numpy as np

    vector = np.array([3, 4, 0])
    normalized = normalize(vector)
    expected = np.array([0.6, 0.8, 0])
    assert np.allclose(normalized, expected), "Vector normalization failed"

    # Test commutator function
    A = np.array([[1, 0], [0, -1]])
    B = np.array([[0, 1], [1, 0]])
    comm = commutator(A, B)
    expected_comm = np.array([[0, 2], [-2, 0]])
    assert np.allclose(comm, expected_comm), "Commutator calculation failed"

    # Test get_angles function
    unit_vector = np.array([0, 0, 1])
    theta, phi = get_angles(unit_vector)
    assert np.isclose(theta, 0.0), "Theta should be 0 for z-axis"

    # Test random_angles function
    theta, phi = random_angles()
    assert 0 <= theta <= np.pi, f"Theta out of range: {theta}"
    assert 0 <= phi <= 2 * np.pi, f"Phi out of range: {phi}"
    
    """Run all core math tests."""


