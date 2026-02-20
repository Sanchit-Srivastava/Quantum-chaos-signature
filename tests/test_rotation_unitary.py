"""
Projector-based tests for the spin-1 rotation unitary U_rotate.

Checks that rotating the |+z><+z| projector by U(theta, phi)
produces the |+_{theta,phi}><+_{theta,phi}| projector.
"""

import numpy as np
import itertools

from src.core.states.basis import dicke_basis
from src.core.operators.spin import U_rotate

ATOL_STRICT = 1e-12
ATOL_MAIN = 1e-10


def projector(psi: np.ndarray) -> np.ndarray:
    psi = psi / np.linalg.norm(psi)
    return np.outer(psi, psi.conj())


def test_rotation_maps_plusz_projector_to_plus_axis_projector():
    thetas = [0.0, np.pi / 6, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi]
    phis = [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi, 3 * np.pi / 2]

    plus_z = dicke_basis(0.0, 0.0)["+"]
    rho_ref = projector(plus_z)

    for theta, phi in itertools.product(thetas, phis):
        U = U_rotate(theta, phi)
        # Unitarity sanity
        assert np.allclose(U @ U.conj().T, np.eye(3), atol=ATOL_STRICT)

        rho_rot = U @ rho_ref @ U.conj().T
        target = dicke_basis(theta, phi)["+"]
        rho_target = projector(target)

        # Projector properties
        assert np.allclose(rho_rot, rho_rot.conj().T, atol=ATOL_STRICT)
        assert np.allclose(rho_rot @ rho_rot, rho_rot, atol=ATOL_MAIN)

        # Main check: action on projector matches target projector
        assert np.allclose(rho_rot, rho_target, atol=ATOL_MAIN)


def test_edge_cases_theta_zero_phi_any_projector():
    plus_z = dicke_basis(0.0, 0.0)["+"]
    rho_ref = projector(plus_z)

    for phi in [0.0, np.pi / 3, np.pi / 2, np.pi, 3 * np.pi / 2]:
        U = U_rotate(0.0, phi)
        rho_rot = U @ rho_ref @ U.conj().T
        assert np.allclose(rho_rot, rho_ref, atol=ATOL_MAIN)


def test_edge_cases_phi_zero_various_theta_projector():
    plus_z = dicke_basis(0.0, 0.0)["+"]
    rho_ref = projector(plus_z)

    for theta in [0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]:
        U = U_rotate(theta, 0.0)
        rho_rot = U @ rho_ref @ U.conj().T
        rho_target = projector(dicke_basis(theta, 0.0)["+"])
        assert np.allclose(rho_rot, rho_target, atol=ATOL_MAIN)
