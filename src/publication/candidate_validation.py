"""Bounded, physicist-facing validation of the feasible KCBS candidate."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from src.kcbs.feasible import KCBS_MAXIMUM, feasible_kcbs_result
from src.systems.qkt.unitary import U_qkt
from src.utils.parallel import resolve_workers

from .hybrid import hybrid_grid, plot_policy_comparison
from .metrics import HybridSettings, KCBSSettings, derive_seed


SMOKE_ARRAY_FIELDS = (
    "raw_scores",
    "penalized_scores",
    "feasible_scores",
    "adjacent_overlaps",
    "feasible_adjacent_overlaps",
    "optimizer_successes",
    "refinement_successes",
    "accepted_starts",
    "starts_attempted",
    "replication_spreads",
    "initializer_gate_valid_mask",
    "valid_mask",
    "hybrid_penalty_gate_raw",
    "hybrid_mean",
    "initializer_gate_valid_fraction",
)

KNOWN_ARRAY_NAMES = {
    "target": "known_targets",
    "initializer_raw": "known_initializer_raw_scores",
    "initializer_penalized": "known_initializer_penalized_scores",
    "feasible": "known_feasible_scores",
    "valid": "known_valid",
    "maximum_adjacent_amplitude": "known_max_adjacent_amplitudes",
    "starts_attempted": "known_starts_attempted",
    "initializer_converged": "known_initializer_successes",
    "refinement_converged": "known_refinement_successes",
    "accepted_starts": "known_accepted_starts",
    "selected_start": "known_selected_start_indices",
    "confirming_start": "known_confirming_start_indices",
    "replication_spread": "known_replication_spreads",
}


def _known_states() -> tuple[tuple[str, np.ndarray, float], ...]:
    states: list[tuple[str, np.ndarray, float]] = []
    for index, axis in enumerate(("x", "y", "z")):
        vector = np.zeros(3, dtype=complex)
        vector[index] = 1.0
        states.append(
            (f"cartesian_{axis}", np.outer(vector, vector.conj()), KCBS_MAXIMUM)
        )
    states.append(("maximally_mixed", np.eye(3, dtype=complex) / 3.0, 5.0 / 3.0))
    return tuple(states)


def _known_state_table(settings: KCBSSettings, seed: int) -> dict[str, np.ndarray]:
    rows: list[dict[str, Any]] = []
    for index, (name, rho, target) in enumerate(_known_states()):
        result = feasible_kcbs_result(
            rho,
            seed=derive_seed(seed, 0, index),
            **settings.feasible_solver_options(),
        )
        selected = result.selected
        confirming = result.confirming
        rows.append({
            "state": name,
            "target": target,
            "initializer_raw": result.initializer_raw_value,
            "initializer_penalized": result.initializer_penalized_value,
            "feasible": result.score if result.score is not None else np.nan,
            "valid": result.valid,
            "maximum_adjacent_amplitude": (
                selected.diagnostics.max_adjacent_overlap
                if selected is not None
                else np.nan
            ),
            "starts_attempted": result.starts_attempted,
            "initializer_converged": result.initializer_successes,
            "refinement_converged": result.refinement_successes,
            "accepted_starts": result.accepted_starts,
            "selected_start": selected.start_index if selected is not None else -1,
            "confirming_start": (
                confirming.start_index if confirming is not None else -1
            ),
            "replication_spread": result.replication_spread,
        })

    integer_fields = {
        "starts_attempted",
        "initializer_converged",
        "refinement_converged",
        "accepted_starts",
        "selected_start",
        "confirming_start",
    }
    return {
        name: np.asarray(
            [row[name] for row in rows],
            dtype=np.int16 if name in integer_fields else None,
        )
        for name in rows[0]
    }


def _known_state_summary(table: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    summary = []
    for index, name in enumerate(table["state"]):
        summary.append({
            "state": str(name),
            "target": float(table["target"][index]),
            "initializer_raw": float(table["initializer_raw"][index]),
            "initializer_penalized": float(
                table["initializer_penalized"][index]
            ),
            "feasible": float(table["feasible"][index]),
            "valid": bool(table["valid"][index]),
            "maximum_adjacent_amplitude": float(
                table["maximum_adjacent_amplitude"][index]
            ),
            "starts": {
                "attempted": int(table["starts_attempted"][index]),
                "initializer_converged": int(
                    table["initializer_converged"][index]
                ),
                "refinement_converged": int(
                    table["refinement_converged"][index]
                ),
                "accepted": int(table["accepted_starts"][index]),
                "selected": int(table["selected_start"][index]),
                "confirming": int(table["confirming_start"][index]),
                "score_spread": float(table["replication_spread"][index]),
            },
        })
    return summary


def _kappa_label(kappa: float) -> str:
    return f"{float(kappa):g}".replace("-", "minus_").replace(".", "p")


def _compare_grids(
    serial: dict[str, np.ndarray],
    process: dict[str, np.ndarray],
    *,
    tolerance: float,
) -> dict[str, Any]:
    if serial.keys() != process.keys():
        missing = sorted(set(serial).symmetric_difference(process))
        return {
            "passed": False,
            "maximum_absolute_difference": None,
            "mismatched_fields": missing,
        }

    maximum_difference = 0.0
    mismatched: list[str] = []
    for name, first_value in serial.items():
        first = np.asarray(first_value)
        second = np.asarray(process[name])
        if first.shape != second.shape:
            mismatched.append(name)
        elif np.issubdtype(first.dtype, np.inexact):
            finite = np.isfinite(first) & np.isfinite(second)
            if np.any(finite):
                maximum_difference = max(
                    maximum_difference,
                    float(np.max(np.abs(first[finite] - second[finite]))),
                )
            if not np.allclose(
                first, second, rtol=0.0, atol=tolerance, equal_nan=True
            ):
                mismatched.append(name)
        elif not np.array_equal(first, second):
            mismatched.append(name)
    return {
        "passed": not mismatched,
        "maximum_absolute_difference": maximum_difference,
        "mismatched_fields": mismatched,
    }


def _print_check(label: str, passed: bool, detail: str) -> None:
    print(f"{'PASS' if passed else 'FAIL':4s}  {label}: {detail}")


def run_candidate_validation(
    config: dict, seed: int, workers: int
) -> tuple[dict, dict, dict, dict]:
    """Run known-state, independent-start, process, and paired-plot checks."""

    process_workers = resolve_workers(workers)
    if process_workers < 2:
        raise ValueError("kcbs_candidate_validation requires at least two workers")

    params = config["parameters"]
    p = float(params["p"])
    kappas = tuple(float(value) for value in params["kappas"])
    if not kappas:
        raise ValueError("kcbs_candidate_validation requires at least one kappa")
    n_steps = int(params["n_steps"])
    resolution = int(params["resolution"])
    score_tolerance = float(params["score_tolerance"])
    process_tolerance = float(params["process_tolerance"])
    kcbs = KCBSSettings.from_mapping(params["kcbs"])
    temporal = HybridSettings.from_mapping(params["temporal"])
    if kcbs.constraint_policy != "feasible_slsqp":
        raise ValueError("kcbs_candidate_validation requires feasible_slsqp")

    known = _known_state_table(kcbs, seed)
    pure_errors = np.abs(known["feasible"][:3] - KCBS_MAXIMUM)
    mixed_error = abs(known["feasible"][3] - 5.0 / 3.0)
    distinct_starts = known["selected_start"] != known["confirming_start"]
    pure_passed = bool(
        np.all(known["valid"][:3]) and np.all(pure_errors <= score_tolerance)
    )
    mixed_passed = bool(known["valid"][3] and mixed_error <= score_tolerance)
    starts_passed = bool(
        np.all(known["valid"])
        and np.all(distinct_starts)
        and np.all(known["replication_spread"] <= kcbs.replication_tolerance)
    )

    theta = np.linspace(0.0, np.pi, resolution)
    phi = np.linspace(-np.pi, np.pi, resolution)
    arrays: dict[str, Any] = {
        saved_name: known[column]
        for column, saved_name in KNOWN_ARRAY_NAMES.items()
    }
    arrays.update({
        "theta": theta,
        "phi": phi,
        "p": p,
        "n_steps": n_steps,
        "resolution": resolution,
    })
    figures: dict[str, Any] = {}
    smoke_rows: list[dict[str, Any]] = []
    process_checks: dict[str, Any] = {}
    smoke_amplitudes: list[np.ndarray] = []

    for kappa in kappas:
        common = {
            "unitary": U_qkt(p, kappa, 1),
            "theta": theta,
            "phi": phi,
            "n_steps": n_steps,
            "kcbs": kcbs,
            "temporal": temporal,
            "seed": seed,
            "deduplicate_sphere": True,
            "store_time_series": True,
            "progress": False,
        }
        serial = hybrid_grid(**common, workers=1)
        process = hybrid_grid(**common, workers=process_workers)
        comparison = _compare_grids(
            serial, process, tolerance=process_tolerance
        )
        label = _kappa_label(kappa)
        process_checks[label] = comparison
        canonical = serial["canonical_source_mask"]
        smoke_amplitudes.append(
            np.asarray(serial["feasible_adjacent_overlaps"])[canonical].ravel()
        )
        arrays.update({
            f"kappa_{label}_{name}": serial[name]
            for name in SMOKE_ARRAY_FIELDS
        })
        figures[f"penalty_vs_feasible_kappa_{label}"] = plot_policy_comparison(
            theta,
            phi,
            serial["hybrid_penalty_gate_raw"],
            serial["hybrid_mean"],
            serial["initializer_gate_valid_fraction"],
        )
        penalty_field = serial["hybrid_penalty_gate_raw"]
        smoke_rows.append({
            "kappa": kappa,
            "hybrid_initializer_raw_mean": float(
                np.nanmean(serial["hybrid_initializer_raw"])
            ),
            "hybrid_initializer_penalized_mean": float(
                np.nanmean(serial["hybrid_initializer_penalized"])
            ),
            "hybrid_penalty_gate_raw_mean": float(np.nanmean(penalty_field)),
            "penalty_gate_has_finite_values": bool(
                np.any(np.isfinite(penalty_field))
            ),
            "hybrid_feasible_mean": float(np.nanmean(serial["hybrid_mean"])),
            "feasible_valid_fraction": float(
                np.mean(serial["valid_mask"][canonical])
            ),
            "maximum_adjacent_amplitude": float(
                np.nanmax(serial["feasible_adjacent_overlaps"][canonical])
            ),
            "serial_process_maximum_difference": comparison[
                "maximum_absolute_difference"
            ],
        })

    maximum_amplitude = float(
        np.nanmax(
            np.concatenate([known["maximum_adjacent_amplitude"], *smoke_amplitudes])
        )
    )
    overlap_passed = bool(maximum_amplitude <= kcbs.feasibility_tolerance)
    process_passed = all(check["passed"] for check in process_checks.values())
    maximum_process_difference = max(
        float(check["maximum_absolute_difference"] or 0.0)
        for check in process_checks.values()
    )
    smoke_valid = all(row["feasible_valid_fraction"] == 1.0 for row in smoke_rows)
    penalty_fields_present = all(
        row["penalty_gate_has_finite_values"] for row in smoke_rows
    )

    checks = {
        "cartesian_pure_benchmarks": {
            "passed": pure_passed,
            "states": [str(name) for name in known["state"][:3]],
            "target": KCBS_MAXIMUM,
            "maximum_absolute_error": float(np.max(pure_errors)),
            "tolerance": score_tolerance,
        },
        "maximally_mixed_benchmark": {
            "passed": mixed_passed,
            "target": 5.0 / 3.0,
            "absolute_error": float(mixed_error),
            "tolerance": score_tolerance,
        },
        "independent_deterministic_starts": {
            "passed": starts_passed,
            "all_selected_and_confirming_starts_distinct": bool(
                np.all(distinct_starts)
            ),
            "maximum_score_spread": float(
                np.nanmax(known["replication_spread"])
            ),
            "tolerance": kcbs.replication_tolerance,
        },
        "adjacent_projectors": {
            "passed": overlap_passed,
            "maximum_adjacent_amplitude": maximum_amplitude,
            "amplitude_tolerance": kcbs.feasibility_tolerance,
            "maximum_projector_overlap": maximum_amplitude**2,
            "projector_overlap_tolerance": kcbs.feasibility_tolerance**2,
        },
        "serial_and_multiprocessing": {
            "passed": bool(process_passed),
            "workers": process_workers,
            "maximum_absolute_difference": maximum_process_difference,
            "tolerance": process_tolerance,
            "by_kappa": process_checks,
        },
        "paired_penalty_vs_feasible_smoke": {
            "passed": bool(
                smoke_valid
                and penalty_fields_present
                and len(figures) == len(kappas)
            ),
            "kappas": kappas,
            "figure_stems": tuple(figures),
            "all_feasible_state_times_valid": bool(smoke_valid),
            "each_penalty_gate_field_has_finite_values": bool(
                penalty_fields_present
            ),
        },
    }
    failed = [name for name, check in checks.items() if not check["passed"]]
    summary = {
        "paper_quality_status": "failed" if failed else "complete",
        "paper_quality_failure": (
            "failed checks: " + ", ".join(failed) if failed else None
        ),
        "candidate_status": "work_in_progress_requires_author_review",
        "checks": checks,
        "known_states": _known_state_summary(known),
        "smoke": smoke_rows,
        "kcbs_settings": asdict(kcbs),
        "temporal_settings": asdict(temporal),
    }

    print("KCBS feasible-candidate validation")
    _print_check(
        "three Cartesian pure benchmarks",
        pure_passed,
        f"max |S-sqrt(5)|={np.max(pure_errors):.3e} <= {score_tolerance:.1e}",
    )
    _print_check(
        "maximally mixed benchmark",
        mixed_passed,
        f"|S-5/3|={mixed_error:.3e} <= {score_tolerance:.1e}",
    )
    _print_check(
        "independent deterministic starts",
        starts_passed,
        f"distinct={bool(np.all(distinct_starts))}; "
        f"max score spread={np.nanmax(known['replication_spread']):.3e} "
        f"<= {kcbs.replication_tolerance:.1e}",
    )
    _print_check(
        "adjacent-projector constraints",
        overlap_passed,
        f"max amplitude={maximum_amplitude:.3e} "
        f"<= {kcbs.feasibility_tolerance:.1e}; "
        f"max projector overlap={maximum_amplitude**2:.3e} "
        f"<= {kcbs.feasibility_tolerance**2:.1e}",
    )
    _print_check(
        "serial versus multiprocessing",
        bool(process_passed),
        f"max |difference|={maximum_process_difference:.3e} "
        f"<= {process_tolerance:.1e}",
    )
    _print_check(
        "paired penalty-versus-feasible smoke plots",
        checks["paired_penalty_vs_feasible_smoke"]["passed"],
        ", ".join(figures),
    )

    smoke_table = {
        name: np.asarray([row[name] for row in smoke_rows])
        for name in smoke_rows[0]
    }
    return arrays, summary, figures, {
        "known_states": known,
        "smoke_comparison": smoke_table,
    }


__all__ = ["run_candidate_validation"]
