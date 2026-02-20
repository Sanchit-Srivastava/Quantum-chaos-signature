"""Plotting utilities for consistent matplotlib configuration."""

from __future__ import annotations

import shutil
from functools import lru_cache


@lru_cache(maxsize=1)
def latex_available() -> bool:
    """Check if LaTeX is available for matplotlib text rendering.

    Returns:
        True if latex executable is found in PATH, False otherwise.
    """
    return shutil.which("latex") is not None


def get_plot_rcparams(*, usetex: bool | None = None) -> dict:
    """Get matplotlib rcParams for publication-quality plots.

    Args:
        usetex: Whether to use LaTeX for text rendering. If None, auto-detect.

    Returns:
        Dictionary of rcParams suitable for plt.rcParams.update().
    """
    use_latex = usetex if usetex is not None else latex_available()

    params = {
        "font.family": "serif",
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }

    if use_latex:
        params.update(
            {
                "text.usetex": True,
                "font.serif": ["Computer Modern Roman"],
            }
        )
    else:
        params.update(
            {
                "text.usetex": False,
                "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            }
        )

    return params
