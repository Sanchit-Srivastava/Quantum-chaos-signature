"""
Unit tests for the core.operators module.

Tests spin operators and U_rotate functionality.
"""

import sys
import os
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


def test_spin_module():
    """Test the spin operators module."""
    from src.core.operators.spin import spin, U_rotate

    # Test spin operator
    theta, phi = np.pi / 4, np.pi / 3
    S = spin(theta, phi)

    assert S.shape == (3, 3), f"Expected (3,3) matrix, got {S.shape}"
    assert np.allclose(S, S.conj().T), "Spin operator should be Hermitian"

    # Test U_rotate operator
    U = U_rotate(theta, phi)
    assert U.shape == (3, 3), f"Expected (3,3) matrix, got {U.shape}"
    assert np.allclose(U @ U.conj().T, np.eye(3)), "U_rotate should be unitary"



