"""This module contains the function to generate the QKT evolution Unitary

NOTE: This module is maintained for backward compatibility.
New code should import from src.systems.qkt.unitary instead.
"""

import warnings

# Issue deprecation warning when module is imported
warnings.warn(
    "src.qkt.evolve is deprecated. "
    "Please use 'from src.systems.qkt.unitary import U_qkt' instead. "
    "This module will be removed in a future version.",
    DeprecationWarning,
    stacklevel=2,
)

# Re-export from the new systems module for backward compatibility
from src.systems.qkt.unitary import U_qkt

__all__ = ["U_qkt"]
