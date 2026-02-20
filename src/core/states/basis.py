"""
Quantum state representations and basis transformations.

This module provides functions for creating and manipulating quantum states,
including Dicke states, basis transformations, and density matrices.
"""

import numpy as np
from .rotations import R_rotate
from ...utils.cache import round_angle as _round_angle, freeze_array as _freeze

# Euclidean basis states
# Standard Euclidean basis state along the x-axis using the identity matrix
e_x = np.eye(3)[0]
e_y = np.eye(3)[1]
e_z = np.eye(3)[2]  # Standard Euclidean basis state along the z-axis


def rotated_basis(theta: float, phi: float) -> dict[str, np.ndarray]:
    """
    Compute rotated basis vectors using a rotation defined by polar (theta) and azimuthal (phi) angles.

    Args:
        theta (float): Polar angle in radians.
        phi (float): Azimuthal angle in radians.

    Returns:
        dict[str, np.ndarray]: A dictionary with keys 'x', 'y', and 'z' corresponding to the rotated basis vectors.

    Notes:
        Relies on the externally defined R_rotate, e_x, e_y, and e_z.
    """
    R = R_rotate(theta, phi)
    return {"x": R @ e_x, "y": R @ e_y, "z": R @ e_z}


def dicke_basis(theta: float, phi: float) -> dict[str, np.ndarray]:
    """
    Compute the Dicke basis states for the rotated coordinate system defined by the given angles.

    Parameters:
        theta (float): The polar angle (in radians) for the rotation.
        phi (float): The azimuthal angle (in radians) for the rotation.

    Returns:
        dict: A dictionary with the following keys:
              0   : Eigen vector corresponding to m=0.
              '+' : Eigen vector corresponding to m=1.
              '-' : Eigen vector corresponding to m=-1.

    Notes:
        This function utilizes `rotated_basis` to compute the rotated Euclidean basis vectors.
    """
    rotated = rotated_basis(theta, phi)
    x_rot, y_rot, z_rot = rotated["x"], rotated["y"], rotated["z"]

    sqrt2_inv = 1 / np.sqrt(2)
    dicke = {
        "0": z_rot,
        "+": sqrt2_inv * (x_rot + 1j * y_rot),
        "-": sqrt2_inv * (x_rot - 1j * y_rot),
    }
    return dicke


def dicke_state(theta: float, phi: float, state_label: str) -> np.ndarray:
    """
    Compute the density matrix for the Dicke state with magnetic quantum number m.

    Args:
        theta (float): Polar angle in radians.
        phi (float): Azimuthal angle in radians.
        state_label (str): State label ('0', '+', or '-').

    Returns:
        np.ndarray: Density matrix corresponding to the selected Dicke state.
    """
    state_vector = dicke_basis(theta, phi)[state_label]
    # Reshape to column vector and multiply with conjugate transpose to get density matrix
    return state_vector[:, None] @ state_vector.conj().T[None, :]
