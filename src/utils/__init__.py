"""Utility module for the Contextuality and Chaos project.

The utils module contains helpful functions for caching, parallel processing, and output management.
"""

from .cache import round_angle, freeze_array, memoize
from .output_manager import OutputManager
from .parallel import run_parallel, run_parallel_unordered, resolve_workers
from .reporting import generate_markdown_report, discover_outputs
from .unified_output import UnifiedOutput, get_unified_output
from .plotting import latex_available, get_plot_rcparams

__all__ = [
    "round_angle",
    "freeze_array",
    "memoize",
    "OutputManager",
    "run_parallel",
    "run_parallel_unordered",
    "resolve_workers",
    "generate_markdown_report",
    "discover_outputs",
    "UnifiedOutput",
    "get_unified_output",
    "latex_available",
    "get_plot_rcparams",
]
