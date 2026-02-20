"""Module to construct spin coherent states"""

import numpy as np
from src.core.states.basis import dicke_state


def scs(theta: float, phi: float) -> np.ndarray:
    """
    Generate the density matrix for a maximum angular momentum state along a given axis.

    Parameters:
        theta (float): The polar angle of the spin coherent state.
        phi (float): The azimuthal angle of the spin coherent state.

    Returns:
        np.ndarray: Density matrix representing the spin coherent state.
    """
    # Obtain the rotated '+' state from the dicke basis
    return dicke_state(theta, phi, "+")
