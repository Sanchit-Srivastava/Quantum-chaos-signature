"""
Unit tests for the systems.qkt module.

Tests the QKT unitary evolution functionality.
"""

import numpy as np

from src.systems.qkt.unitary import U_qkt
from src.qkt.evolve import U_qkt as U_qkt_evolve


def test_qkt_unitary_module():
    """Test the QKT unitary module."""
    p, k, n = 0.1, 1.0, 5
    U = U_qkt(p, k, n)

    assert U.shape == (3, 3), f"Expected (3,3) matrix, got {U.shape}"
    assert np.allclose(U @ U.conj().T, np.eye(3)), "QKT unitary should be unitary"


def test_parity_between_qkt_modules():
    """Test that systems.qkt and qkt.evolve produce identical results."""
    p, k, n = 0.1, 1.0, 3

    result_systems = U_qkt(p, k, n)
    result_evolve = U_qkt_evolve(p, k, n)

    assert np.allclose(result_systems, result_evolve), (
        "systems.qkt.unitary and qkt.evolve should produce identical results"
    )
