"""
Unit tests for the core.states module.

Tests basis states and rotation functionality.
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


def test_rotations_module():
    """Test the rotations module."""
    from src.core.states.rotations import R_rotate

    # Test R_rotate function
    theta, phi = np.pi / 4, np.pi / 3
    R = R_rotate(theta, phi)

    assert R.shape == (3, 3), f"Expected (3,3) matrix, got {R.shape}"
    assert np.allclose(np.linalg.det(R), 1.0), "Rotation matrix should have det=1"
