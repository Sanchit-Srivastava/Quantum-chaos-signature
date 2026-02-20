"""
Rotation operators in Euclidean and Hilbert spaces.

This module provides functions for creating rotation matrices and unitary
operators for coordinate transformations in quantum systems.
"""

import numpy as np
import scipy.linalg as la


def R_rotate(theta: float, phi: float) -> np.ndarray:
    """
    Return a 3x3 rotation matrix defined by the angles theta and phi.

    This matrix corresponds to a rotation about the y-axis by theta,
    followed by a rotation about the z-axis by phi.

    Parameters:
        theta (float): Rotation angle (in radians) around the y-axis.
        phi (float): Rotation angle (in radians) around the z-axis.

    Returns:
        numpy.ndarray: The 3x3 rotation matrix.

    Notes:
        The azimuthal angle `phi` is normalized into [0, 2π) to ensure deterministic
        behavior across equivalent angle representations. `theta` is left unchanged
        because its physical domain may intentionally extend beyond [0, π].
    """
    from ..math.tools import normalize_angle as _norm_angle

    phi_n = _norm_angle(phi)

    c_theta = np.cos(theta)
    s_theta = np.sin(theta)
    c_phi = np.cos(phi_n)
    s_phi = np.sin(phi_n)

    R = np.array(
        [
            [c_theta * c_phi, -s_phi, s_theta * c_phi],
            [c_theta * s_phi, c_phi, s_theta * s_phi],
            [-s_theta, 0.0, c_theta],
        ]
    )

    return R


def U_rotate(theta: float, phi: float) -> np.ndarray:
    """
    Computes the unitary rotation operator for a spin-1 system.

    Parameters:
        theta (float): The rotation angle (in radians) around the y-axis.
        phi (float): The rotation angle (in radians) around the z-axis.

    Returns:
        numpy.ndarray: A unitary matrix representing the rotation operator.

    Note:
        This function is moved to avoid circular imports.
        Use the version in operators module instead.
    """
    # This function has been moved to avoid circular imports
    # Import from the operators module
    from ..operators.spin import U_rotate as _U_rotate

    return _U_rotate(theta, phi)
