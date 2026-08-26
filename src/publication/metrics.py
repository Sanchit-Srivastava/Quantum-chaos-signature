"""Shared definitions for the manuscript reproduction workflows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np


CLASSICAL_BOUND = 2.0
KCBS_NORMALIZATION = float(np.sqrt(5.0) - CLASSICAL_BOUND)

ScoreKind = Literal["raw", "penalized"]
ConstraintPolicy = Literal["penalty_gate", "feasible_slsqp"]
SelectionRule = Literal["replicated_best", "best_feasible_fixed5"]


@dataclass(frozen=True)
class KCBSSettings:
    """Settings that determine how a KCBS optimization is interpreted."""

    n_trials: int = 5
    constraint_policy: ConstraintPolicy = "penalty_gate"
    selection_rule: SelectionRule = "replicated_best"
    score_kind: ScoreKind = "raw"
    optimizer_ftol: float = 1e-6
    beta_threshold_offset: float = 0.0
    clip_beta: bool = True
    max_adjacent_overlap: float | None = 1e-3
    warm_start: bool = False
    maximum_trials: int = 20
    retry_block_size: int = 5
    constrained_ftol: float = 1e-12
    constrained_maxiter: int = 1000
    feasibility_tolerance: float = 1e-10
    stationarity_tolerance: float = 1e-6
    bound_tolerance: float = 1e-9
    replication_tolerance: float = 1e-8
    minimum_replicates: int = 2
    smallest_singular_value_guard: float = 1e-8
    condition_number_guard: float = 1e8
    initializer_comparison_gate: float = 1e-3

    def __post_init__(self) -> None:
        if self.n_trials < 1:
            raise ValueError("n_trials must be at least 1")
        if self.constraint_policy not in {"penalty_gate", "feasible_slsqp"}:
            raise ValueError(
                "constraint_policy must be 'penalty_gate' or 'feasible_slsqp'"
            )
        if self.selection_rule not in {
            "replicated_best",
            "best_feasible_fixed5",
        }:
            raise ValueError(
                "selection_rule must be 'replicated_best' or "
                "'best_feasible_fixed5'"
            )
        if (
            self.selection_rule == "best_feasible_fixed5"
            and self.constraint_policy != "feasible_slsqp"
        ):
            raise ValueError(
                "best_feasible_fixed5 requires constraint_policy: feasible_slsqp"
            )
        if self.score_kind not in {"raw", "penalized"}:
            raise ValueError("score_kind must be 'raw' or 'penalized'")
        if self.optimizer_ftol <= 0:
            raise ValueError("optimizer_ftol must be positive")
        if self.beta_threshold_offset < 0:
            raise ValueError("beta_threshold_offset cannot be negative")
        if self.max_adjacent_overlap is not None and self.max_adjacent_overlap <= 0:
            raise ValueError("max_adjacent_overlap must be positive or None")
        if self.constraint_policy == "feasible_slsqp":
            if self.maximum_trials < self.n_trials:
                raise ValueError("maximum_trials cannot be smaller than n_trials")
            if self.retry_block_size < 1 or self.constrained_maxiter < 1:
                raise ValueError(
                    "retry_block_size and constrained_maxiter must be positive"
                )
            if (
                self.selection_rule == "replicated_best"
                and self.minimum_replicates < 2
            ):
                raise ValueError("minimum_replicates must be at least 2")
            if self.selection_rule == "best_feasible_fixed5" and (
                self.n_trials != 5 or self.maximum_trials != 5
            ):
                raise ValueError(
                    "best_feasible_fixed5 requires n_trials and maximum_trials "
                    "to both equal 5"
                )
            positive = (
                self.constrained_ftol,
                self.feasibility_tolerance,
                self.stationarity_tolerance,
                self.smallest_singular_value_guard,
                self.condition_number_guard,
                self.initializer_comparison_gate,
            )
            if self.selection_rule == "replicated_best":
                positive = (*positive, self.replication_tolerance)
            if any(
                not np.isfinite(value) or value <= 0.0 for value in positive
            ):
                raise ValueError(
                    "feasible-policy tolerances must be positive and finite"
                )
            if not np.isfinite(self.bound_tolerance) or self.bound_tolerance < 0.0:
                raise ValueError("bound_tolerance must be finite and nonnegative")
            if self.score_kind != "raw":
                raise ValueError("feasible_slsqp requires score_kind: raw")
            if self.clip_beta:
                raise ValueError(
                    "feasible_slsqp uses only its bound-tolerance roundoff clamp; "
                    "set clip_beta: false"
                )
            if self.warm_start:
                raise ValueError("feasible_slsqp requires warm_start: false")

    def feasible_solver_options(self) -> dict[str, int | float | str]:
        """Map publication settings to the constrained solver interface."""

        return {
            "initial_trials": self.n_trials,
            "maximum_trials": self.maximum_trials,
            "selection_rule": self.selection_rule,
            "retry_block_size": self.retry_block_size,
            "initializer_ftol": self.optimizer_ftol,
            "constrained_ftol": self.constrained_ftol,
            "constrained_maxiter": self.constrained_maxiter,
            "feasibility_tolerance": self.feasibility_tolerance,
            "stationarity_tolerance": self.stationarity_tolerance,
            "bound_tolerance": self.bound_tolerance,
            "replication_tolerance": self.replication_tolerance,
            "minimum_replicates": self.minimum_replicates,
            "smallest_singular_value_guard": self.smallest_singular_value_guard,
            "condition_number_guard": self.condition_number_guard,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "KCBSSettings":
        """Read KCBS settings from the corresponding YAML section."""

        overlap = values.get("max_adjacent_overlap", 1e-3)
        return cls(
            n_trials=int(values.get("n_trials", 5)),
            constraint_policy=str(
                values.get("constraint_policy", "penalty_gate")
            ),
            selection_rule=str(values.get("selection_rule", "replicated_best")),
            score_kind=str(values.get("score_kind", "raw")),
            optimizer_ftol=float(values.get("optimizer_ftol", 1e-6)),
            beta_threshold_offset=float(values.get("beta_threshold_offset", 0.0)),
            clip_beta=bool(values.get("clip_beta", True)),
            max_adjacent_overlap=None if overlap is None else float(overlap),
            warm_start=bool(values.get("warm_start", False)),
            maximum_trials=int(values.get("maximum_trials", 20)),
            retry_block_size=int(values.get("retry_block_size", 5)),
            constrained_ftol=float(values.get("constrained_ftol", 1e-12)),
            constrained_maxiter=int(values.get("constrained_maxiter", 1000)),
            feasibility_tolerance=float(
                values.get("feasibility_tolerance", 1e-10)
            ),
            stationarity_tolerance=float(
                values.get("stationarity_tolerance", 1e-6)
            ),
            bound_tolerance=float(values.get("bound_tolerance", 1e-9)),
            replication_tolerance=float(
                values.get("replication_tolerance", 1e-8)
            ),
            minimum_replicates=int(values.get("minimum_replicates", 2)),
            smallest_singular_value_guard=float(
                values.get("smallest_singular_value_guard", 1e-8)
            ),
            condition_number_guard=float(
                values.get("condition_number_guard", 1e8)
            ),
            initializer_comparison_gate=float(
                values.get("initializer_comparison_gate", 1e-3)
            ),
        )


@dataclass(frozen=True)
class HybridSettings:
    """Temporal parameters in the submitted mean-based hybrid score."""

    tau_pair: float = 0.1
    tau_alt: float = 0.1
    alt_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.tau_pair <= 0 or self.tau_alt <= 0:
            raise ValueError("temporal decay constants must be positive")
        if self.alt_threshold < 0:
            raise ValueError("alt_threshold cannot be negative")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "HybridSettings":
        """Read temporal-detector settings from YAML."""

        return cls(
            tau_pair=float(values.get("tau_pair", 0.1)),
            tau_alt=float(values.get("tau_alt", 0.1)),
            alt_threshold=float(values.get("alt_threshold", 0.5)),
        )


def scalar_summary(values: np.ndarray) -> dict[str, float | int | None]:
    """Return simple finite-value statistics for a saved field."""

    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return {"minimum": None, "maximum": None, "mean": None, "n_finite": 0}
    return {
        "minimum": float(np.min(finite)),
        "maximum": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "n_finite": int(finite.size),
    }


def require_complete_optimization(
    label: str,
    valid_fractions: np.ndarray,
    fields: Mapping[str, Any],
) -> None:
    """Stop a paper run if any KCBS value is missing or rejected."""

    fractions = np.asarray(valid_fractions, dtype=float)
    incomplete = ~np.isfinite(fractions) | ~np.isclose(
        fractions, 1.0, rtol=0.0, atol=1e-12
    )
    if np.any(incomplete):
        finite = fractions[np.isfinite(fractions)]
        minimum = float(np.min(finite)) if finite.size else float("nan")
        raise RuntimeError(
            f"{label} has {int(np.count_nonzero(incomplete))} incomplete entries "
            f"(minimum valid fraction {minimum:g})"
        )

    nonfinite = [
        name for name, values in fields.items() if not np.all(np.isfinite(values))
    ]
    if nonfinite:
        raise RuntimeError(
            f"{label} contains nonfinite values in: " + ", ".join(sorted(nonfinite))
        )


def derive_seed(base_seed: int, *indices: int) -> int:
    """Derive a deterministic uint32 seed for one independent calculation."""

    entropy = [int(base_seed) & 0xFFFFFFFF]
    entropy.extend(int(index) & 0xFFFFFFFF for index in indices)
    return int(np.random.SeedSequence(entropy).generate_state(1, dtype=np.uint32)[0])


def normalized_violation(
    score: float,
    *,
    threshold_offset: float = 0.0,
    clip: bool = True,
) -> float:
    """Convert a KCBS sum into the normalized violation beta-prime."""

    value = float(score)
    if not np.isfinite(value):
        return float("nan")
    if value <= CLASSICAL_BOUND + float(threshold_offset):
        return 0.0
    beta = (value - CLASSICAL_BOUND) / KCBS_NORMALIZATION
    if clip:
        beta = float(np.clip(beta, 0.0, 1.0))
    return float(max(0.0, beta))


def temporal_regularity(
    beta: np.ndarray,
    settings: HybridSettings = HybridSettings(),
) -> dict[str, float]:
    """Evaluate the pair and alternation detectors from the submission."""

    values = np.asarray(beta, dtype=float)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("beta must be a one-dimensional series with at least 2 values")
    if not np.all(np.isfinite(values)):
        return {
            "pair_strength": float("nan"),
            "alt_strength": float("nan"),
            "regularity": float("nan"),
            "irregularity": float("nan"),
            "min_pair_diff": float("nan"),
            "diff_mean": float("nan"),
            "diff_std": float("nan"),
        }

    differences = np.abs(np.diff(values))
    even_mean = float(np.mean(differences[::2]))
    odd_mean = (
        float(np.mean(differences[1::2]))
        if differences[1::2].size
        else float("inf")
    )
    min_pair_diff = min(even_mean, odd_mean)
    pair_strength = float(np.exp(-min_pair_diff / settings.tau_pair))

    diff_mean = float(np.mean(differences))
    diff_std = float(np.std(differences))
    alt_strength = (
        float(np.exp(-diff_std / settings.tau_alt))
        if diff_mean > settings.alt_threshold
        else 0.0
    )
    regularity = max(pair_strength, alt_strength)

    return {
        "pair_strength": pair_strength,
        "alt_strength": alt_strength,
        "regularity": float(regularity),
        "irregularity": float(1.0 - regularity),
        "min_pair_diff": float(min_pair_diff),
        "diff_mean": diff_mean,
        "diff_std": diff_std,
    }


def hybrid_components(
    beta: np.ndarray,
    return_probabilities: np.ndarray,
    settings: HybridSettings = HybridSettings(),
) -> dict[str, float]:
    """Return mean- and standard-deviation-based hybrid score components."""

    beta_values = np.asarray(beta, dtype=float)
    returns = np.asarray(return_probabilities, dtype=float)
    if beta_values.ndim != 1 or returns.ndim != 1:
        raise ValueError("beta and return_probabilities must be one-dimensional")
    if beta_values.shape != returns.shape:
        raise ValueError("beta and return_probabilities must have the same length")
    if beta_values.size < 2:
        raise ValueError("at least two time steps are required")

    if not np.all(np.isfinite(beta_values)) or not np.all(np.isfinite(returns)):
        keys = (
            "hybrid_mean",
            "hybrid_std",
            "mean_beta",
            "std_beta",
            "return_mean",
            "return_decay",
            "pair_strength",
            "alt_strength",
            "regularity",
            "irregularity",
            "min_pair_diff",
            "diff_mean",
            "diff_std",
        )
        return {key: float("nan") for key in keys}

    mean_beta = float(np.mean(beta_values))
    std_beta = float(np.std(beta_values))
    return_mean = float(np.mean(returns))
    return_decay = float(np.clip(1.0 - return_mean, 0.0, 1.0))
    temporal = temporal_regularity(beta_values, settings)
    irregularity = temporal["irregularity"]

    return {
        "hybrid_mean": float(return_decay * mean_beta * irregularity),
        "hybrid_std": float(return_decay * std_beta * irregularity),
        "mean_beta": mean_beta,
        "std_beta": std_beta,
        "return_mean": return_mean,
        "return_decay": return_decay,
        **temporal,
    }
