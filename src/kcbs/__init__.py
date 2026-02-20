"""
KCBS (Klyachko-Can-Binicioglu-Shumovsky) contextuality optimization.

This module provides tools for computing quantum contextuality violations
using gradient-based optimization methods.
"""

from .objective import kcbs_objective
from .optimize import kcbs_violation, kcbs_violation_result
from .result import KCBSResult

__all__ = ["kcbs_objective", "kcbs_violation", "kcbs_violation_result", "KCBSResult"]
