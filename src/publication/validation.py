"""Executable numerical checks reported in the submitted appendix."""

from __future__ import annotations

import numpy as np

from .global_sweep import sample_coherent_directions
from .metrics import derive_seed


def _optimize_validation_state(
    rho: np.ndarray,
    *,
    n_trials: int,
    seed: int,
    ftol: float,
) -> dict[str, object]:
    from src.kcbs.optimize import kcbs_violation_result

    result = kcbs_violation_result(
        np.asarray(rho, dtype=complex),
        n_trials=n_trials,
        seed=seed,
        profile=False,
        ftol=ftol,
    )
    return {
        "raw_value": result.raw_value,
        "penalized_value": result.value,
        "orthogonality_residual": result.orthogonality_residual,
        "max_adjacent_overlap": result.max_adjacent_overlap,
        "penalty": result.penalty,
        "n_trials": result.n_trials,
        "n_success": result.n_success,
        "n_fail": result.n_fail,
        "best_trial": result.best_trial,
        "optimizer_status": result.optimizer_status,
        "optimizer_message": result.optimizer_message,
    }


def validate_known_states(
    *,
    trials_per_state: int = 120,
    seed: int = 0,
    ftol: float = 1e-6,
) -> dict[str, object]:
    """Optimize three Cartesian pure states and the maximally mixed state."""

    if trials_per_state < 1:
        raise ValueError("trials_per_state must be at least 1")
    states: dict[str, np.ndarray] = {}
    for index, name in enumerate(("cartesian_x", "cartesian_y", "cartesian_z")):
        vector = np.zeros(3, dtype=complex)
        vector[index] = 1.0
        states[name] = np.outer(vector, vector.conj())
    states["maximally_mixed"] = np.eye(3, dtype=complex) / 3.0

    results = {
        name: _optimize_validation_state(
            rho,
            n_trials=trials_per_state,
            seed=derive_seed(seed, index),
            ftol=ftol,
        )
        for index, (name, rho) in enumerate(states.items())
    }
    total_trials = sum(int(result["n_trials"]) for result in results.values())
    total_success = sum(int(result["n_success"]) for result in results.values())
    return {
        "states": results,
        "total_trials": total_trials,
        "total_success": total_success,
        "all_starts_converged": total_success == total_trials,
    }


def validate_evolved_states(
    *,
    p: float = 0.5,
    kappa: float = 2.5,
    n_states: int = 250,
    max_time: int = 200,
    n_trials: int = 5,
    seed: int = 0,
    ftol: float = 1e-6,
) -> dict[str, np.ndarray | float | int]:
    """Audit optimizer success and residuals on deterministic evolved states."""

    from src.systems.qkt.unitary import U_qkt

    if n_states < 1 or max_time < 1 or n_trials < 1:
        raise ValueError("n_states, max_time, and n_trials must be at least 1")
    theta, phi = sample_coherent_directions(n_states, seed=derive_seed(seed, 0))
    rng = np.random.default_rng(derive_seed(seed, 1))
    times = rng.integers(1, max_time + 1, size=n_states)
    raw_values = np.full(n_states, np.nan, dtype=float)
    penalized_values = np.full(n_states, np.nan, dtype=float)
    overlaps = np.full(n_states, np.nan, dtype=float)
    residuals = np.full(n_states, np.nan, dtype=float)
    successes = np.zeros(n_states, dtype=int)

    for index in range(n_states):
        from .hybrid import coherent_state_vector

        initial = coherent_state_vector(float(theta[index]), float(phi[index]))
        state = U_qkt(float(p), float(kappa), int(times[index])) @ initial
        state = state / np.linalg.norm(state)
        result = _optimize_validation_state(
            np.outer(state, state.conj()),
            n_trials=n_trials,
            seed=derive_seed(seed, 2, index),
            ftol=ftol,
        )
        raw_values[index] = float(result["raw_value"])
        penalized_values[index] = float(result["penalized_value"])
        overlaps[index] = float(result["max_adjacent_overlap"])
        residuals[index] = float(result["orthogonality_residual"])
        successes[index] = int(result["n_success"])

    valid = np.isfinite(overlaps) & (successes > 0)
    return {
        "theta": theta,
        "phi": phi,
        "times": times,
        "raw_values": raw_values,
        "penalized_values": penalized_values,
        "max_adjacent_overlaps": overlaps,
        "orthogonality_residuals": residuals,
        "successful_starts": successes,
        "states_with_success": int(np.count_nonzero(valid)),
        "median_max_adjacent_overlap": float(np.nanmedian(overlaps)),
        "maximum_max_adjacent_overlap": float(np.nanmax(overlaps)),
    }


def run_validation(
    config: dict, seed: int, workers: int
) -> tuple[dict, dict, dict, dict]:
    """Run the optimizer checks reported in the manuscript appendix."""

    del workers
    params = config["parameters"]
    known = validate_known_states(
        trials_per_state=int(params["trials_per_known_state"]),
        seed=seed,
        ftol=float(params["optimizer_ftol"]),
    )
    evolved = validate_evolved_states(
        p=float(params["p"]),
        kappa=float(params["kappa"]),
        n_states=int(params["n_evolved_states"]),
        max_time=int(params["max_time"]),
        n_trials=int(params["evolved_trials"]),
        seed=seed,
        ftol=float(params["optimizer_ftol"]),
    )
    arrays = {
        name: value
        for name, value in evolved.items()
        if isinstance(value, (np.ndarray, int, float, np.number))
    }
    summary = {
        "known_states": known,
        "evolved_states": {
            name: value
            for name, value in evolved.items()
            if not isinstance(value, np.ndarray)
        },
    }
    tables = {
        "optimizer_validation": {
            "theta": evolved["theta"],
            "phi": evolved["phi"],
            "time": evolved["times"],
            "raw_value": evolved["raw_values"],
            "penalized_value": evolved["penalized_values"],
            "max_adjacent_overlap": evolved["max_adjacent_overlaps"],
            "orthogonality_residual": evolved["orthogonality_residuals"],
            "successful_starts": evolved["successful_starts"],
        }
    }
    return arrays, summary, {}, tables
