"""Experiment registry.

Provides a central mapping from experiment name -> runner callable.
Runners follow the signature: (cfg: RunConfig, ctx: RunContext) -> None.
"""

from __future__ import annotations

from typing import Callable, Dict

from src.config import RunConfig
from src.run_context import RunContext

# Import concrete experiment modules
from .average_contour import run_average_contour
from .classical_lyapunov_contour import run_classical_lyapunov_contour
from .classical_phase_space import run_classical_phase_space
from .chaos_contextuality_std import run_chaos_contextuality_std
from .kcbs_vs_kappa import run_kcbs_vs_kappa
from .temporal_std_hybrid_chaos import run_temporal_std_hybrid_chaos

ExperimentRunner = Callable[[RunConfig, RunContext], object]

EXPERIMENT_REGISTRY: Dict[str, ExperimentRunner] = {
    "average_contour": run_average_contour,
    "classical_lyapunov_contour": run_classical_lyapunov_contour,
    "classical_phase_space": run_classical_phase_space,
    "chaos_contextuality_std": run_chaos_contextuality_std,
    "kcbs_vs_kappa": run_kcbs_vs_kappa,
    "temporal_std_hybrid_chaos": run_temporal_std_hybrid_chaos,
}
