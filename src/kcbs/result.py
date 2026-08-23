"""KCBS optimization result structures.

Centralized definition of KCBSResult used across KCBS optimization entrypoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class KCBSResult:
    """Structured result for a KCBS optimization run.

    Attributes
    ----------
    value : float | None
        Best penalized objective value found, ``raw_value - penalty``. This
        retains the historical meaning of ``value`` for backward compatibility.
    params : np.ndarray | None
        Parameter vector (10,) achieving ``value`` or None
    n_trials : int
        Number of trials requested
    n_success : int
        Number of optimizer successes (scipy ``result.success``)
    status : str
        'ok' if at least one success else 'fail'
    message : str
        Aggregate message / summary (always non-empty post-run)
    n_fail : int
        Number of failed optimization attempts
    errors : tuple[str, ...]
        Truncated tuple of up to first 3 optimizer error messages
    best_trial : int | None
        Index of trial achieving ``value`` or None if no success
    total_time : float | None
        Wall clock time (seconds) for the full multi-start optimization
    total_evals : int | None
        Total objective evaluations across all trials (if available)
    evals_per_success : float | None
        Average evaluations per successful trial (float or None)
    trial_evals : tuple[int, ...]
        Objective evaluation counts per trial (length n_trials)
    trial_success : tuple[bool, ...]
        Bool flags per trial indicating optimizer success
    trial_starts : tuple[np.ndarray, ...]
        Starting parameter vectors used per trial
    trial_times : tuple[float | None, ...]
        Wall times per trial in seconds (None if profiling disabled)
    raw_value : float | None
        Unpenalized KCBS sum at ``params``.
    orthogonality_residual : float | None
        Sum of squared overlaps between adjacent KCBS directions.
    penalty : float | None
        Weighted orthogonality penalty subtracted from ``raw_value``.
    penalty_weight : float
        Weight multiplying ``orthogonality_residual``.
    max_adjacent_overlap : float | None
        Largest absolute overlap between adjacent KCBS directions.
    optimizer_status : int | None
        SciPy status code for the best successful trial, when available.
    optimizer_message : str
        SciPy message for the best successful trial.
    optimizer_nit, optimizer_nfev, optimizer_njev : int | None
        Iteration and evaluation counts for the best successful trial.
    trial_terminal_params : tuple[np.ndarray | None, ...]
        Finite terminal parameter vectors returned by each optimizer trial.
        Entries are ``None`` when a trial raises or has no finite length-10
        endpoint.
    """

    value: Optional[float]
    params: Optional[np.ndarray]
    n_trials: int
    n_success: int
    status: str
    message: str = ""
    n_fail: int = 0
    errors: tuple[str, ...] = ()
    best_trial: Optional[int] = None
    total_time: float | None = None
    total_evals: int | None = None
    evals_per_success: float | None = None
    trial_evals: tuple[int, ...] = ()
    trial_success: tuple[bool, ...] = ()
    trial_starts: tuple[np.ndarray, ...] = ()
    trial_times: tuple[float | None, ...] = ()
    raw_value: Optional[float] = None
    orthogonality_residual: Optional[float] = None
    penalty: Optional[float] = None
    penalty_weight: float = 1000.0
    max_adjacent_overlap: Optional[float] = None
    optimizer_status: Optional[int] = None
    optimizer_message: str = ""
    optimizer_nit: Optional[int] = None
    optimizer_nfev: Optional[int] = None
    optimizer_njev: Optional[int] = None
    trial_terminal_params: tuple[np.ndarray | None, ...] = ()

    def __iter__(self):  # Allow tuple unpacking convenience
        yield self.value
        yield self.params

    def as_tuple(self):  # Explicit helper
        return self.value, self.params

    def as_dict(self, include_starts: bool = False) -> dict:  # legacy-friendly name
        return self.to_dict(include_starts=include_starts)

    @property
    def succeeded(self) -> bool:
        return self.value is not None

    @property
    def penalized_value(self) -> float | None:
        """Return the legacy penalized value under an explicit name."""
        return self.value

    @property
    def mean_trial_time(self) -> float | None:
        if not self.trial_times:
            return None
        vals = [t for t in self.trial_times if t is not None]
        return float(np.mean(vals)) if vals else None

    @property
    def median_evals(self) -> float | None:
        if not self.trial_evals:
            return None
        return float(np.median(self.trial_evals))

    @property
    def p95_evals(self) -> float | None:
        if not self.trial_evals:
            return None
        return float(np.percentile(self.trial_evals, 95))

    def to_dict(self, include_starts: bool = False) -> dict:
        d = {
            "value": self.value,
            "penalized_value": self.penalized_value,
            "params": self.params.tolist() if self.params is not None else None,
            "n_trials": self.n_trials,
            "n_success": self.n_success,
            "status": self.status,
            "message": self.message,
            "n_fail": self.n_fail,
            "errors": list(self.errors),
            "best_trial": self.best_trial,
            "total_time": self.total_time,
            "total_evals": self.total_evals,
            "evals_per_success": self.evals_per_success,
            "trial_evals": list(self.trial_evals),
            "trial_success": list(self.trial_success),
            "trial_times": list(self.trial_times),
            "raw_value": self.raw_value,
            "orthogonality_residual": self.orthogonality_residual,
            "penalty": self.penalty,
            "penalty_weight": self.penalty_weight,
            "max_adjacent_overlap": self.max_adjacent_overlap,
            "optimizer_status": self.optimizer_status,
            "optimizer_message": self.optimizer_message,
            "optimizer_nit": self.optimizer_nit,
            "optimizer_nfev": self.optimizer_nfev,
            "optimizer_njev": self.optimizer_njev,
            "mean_trial_time": self.mean_trial_time,
            "median_evals": self.median_evals,
            "p95_evals": self.p95_evals,
        }
        if include_starts:
            d["trial_starts"] = [arr.tolist() for arr in self.trial_starts]
            d["trial_terminal_params"] = [
                None if arr is None else arr.tolist()
                for arr in self.trial_terminal_params
            ]
        return d
