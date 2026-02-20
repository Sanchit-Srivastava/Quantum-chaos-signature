"""
Mathematical utilities and numerical tools.

This module provides mathematical utilities, linear algebra helpers,
and other numerical tools used throughout the quantum physics codebase.
"""

import numpy as np


def normalize_angle(phi: float, period: float = 2 * np.pi) -> float:
    """Normalize angle into [0, period).

    Parameters:
        phi (float): Raw angle in radians (may be any real number).
        period (float): Period to wrap into (default 2π).

    Returns:
        float: The wrapped angle in the half-open interval [0, period).
    """
    if period <= 0:
        raise ValueError("period must be positive")
    # Use modulo then correct boundary case where result == period.
    x = float(phi) % period
    if x >= period:  # defensive; % should guarantee < period
        x = 0.0
    return x


def normalize_polar(theta: float) -> float:
    """Clamp polar angle theta into [0, π].

    Any slight numerical overflow outside the closed interval is clipped.

    Parameters:
        theta (float): Raw polar angle.

    Returns:
        float: Clamped angle.
    """
    t = float(theta)
    if t < 0:
        if t > -1e-12:
            t = 0.0
        else:
            # reflect negative angles (not physically standard, but avoid silent misuse)
            raise ValueError("theta must be within [0, pi]; got negative value")
    if t > np.pi:
        if t < np.pi + 1e-12:
            t = float(np.pi)
        else:
            raise ValueError("theta must be within [0, pi]; got value > pi")
    return t


def normalize(vector: np.ndarray) -> np.ndarray:
    """
    Normalizes a vector using its L2 norm.

    Parameters:
        vector (np.ndarray): The input vector to be normalized.

    Returns:
        np.ndarray: The normalized vector if its norm is non-zero, otherwise
        the original vector.
    """
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def commutator(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Compute the commutator of two matrices A and B.

    Parameters:
        A (np.ndarray): First matrix.
        B (np.ndarray): Second matrix.

    Returns:
        np.ndarray: The commutator [A, B] = AB - BA.
    """
    return A @ B - B @ A


def get_angles(v: np.ndarray) -> tuple[float, float]:
    """
    Calculate the spherical angles theta and phi for a given unit vector.

    Parameters:
        v (np.ndarray): A unit vector (3-dimensional) [x, y, z].

    Returns:
        tuple[float, float]: (theta, phi) where theta is the polar angle in [0, pi] and phi is the azimuthal angle in [0, 2π).
    """
    u = normalize(v)
    x, y, z = u
    theta: float = np.arccos(z)
    phi: float = np.arctan2(y, x)
    if phi < 0:
        phi += 2 * np.pi
    return theta, phi


def random_angles() -> tuple[float, float]:
    """
    Generate a pair of random angles for spin orientation.

    This function returns a tuple of two angles, where:
    - The first angle is drawn uniformly from the interval [0, π].
    - The second angle is drawn uniformly from the interval [0, 2π].

    Returns:
        tuple: A tuple of two float values representing the random angles in radians.
    """
    return np.random.uniform(0, np.pi), np.random.uniform(0, 2 * np.pi)
