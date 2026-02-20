from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List
from datetime import datetime
import json
import os
import subprocess
import time

from src.config import RunConfig
from src.run_context import RunContext
from src.utils.unified_output import UnifiedOutput

__all__ = ["run_average_contour"]


# Helper to aggregate per-step violations according to selected mode
# mode: 'per_step_normalize' (default) or 'average_then_normalize'
def _aggregate_violations(
    values: List[float],
    *,
    classical_bound: float,
    normalization_factor: float,
    tol: float,
    mode: str,
) -> float:
    if not values:
        return 0.0
    if mode == "average_then_normalize":
        # Filter per-step to positive excess above (classical_bound + tol),
        # then average the excess and normalize once.
        threshold = classical_bound + tol
        excess = []
        for v in values:
            if v is None:
                excess.append(0.0)
            else:
                excess.append(float(max(0.0, v - threshold)))
        if not excess:
            return 0.0
        avg_excess = float(np.mean(excess))
        norm = avg_excess / normalization_factor
        return float(min(1.0, max(0.0, norm)))
    # Default: normalize each step then average
    normed = []
    threshold = classical_bound + tol
    for v in values:
        if v is not None and v > threshold:
            nv = (v - classical_bound) / normalization_factor
            normed.append(float(min(1.0, max(0.0, nv))))
        else:
            normed.append(0.0)
    return float(np.mean(normed)) if normed else 0.0


# Step selection helper (1-based steps)
def _select_steps(n_iterations: int, selection) -> List[int]:
    """Select which evolution steps to evaluate.

    selection may be:
      - None or "all" (default): all steps 1..n
      - "even": 2,4,6,...
      - "odd": 1,3,5,...
      - "every:K": multiples of K (K, 2K, ...)
      - dict forms:
          {"mode":"every","k":K,"offset":O} or {"every":K, "offset":O}
        where 1-based steps satisfying (i - offset) % K == 0 are chosen.
    """
    if n_iterations < 1:
        return []
    if selection in (None, "all"):
        return list(range(1, n_iterations + 1))
    if isinstance(selection, str):
        s = selection.strip().lower()
        if s == "even":
            return [i for i in range(1, n_iterations + 1) if i % 2 == 0]
        if s == "odd":
            return [i for i in range(1, n_iterations + 1) if i % 2 == 1]
        if s.startswith("every:"):
            try:
                k = int(s.split(":", 1)[1])
            except Exception as e:
                raise ValueError(
                    f"Invalid step_selection '{selection}' (use every:K)"
                ) from e
            if k < 1:
                raise ValueError("every:K must have K>=1")
            return [i for i in range(1, n_iterations + 1) if i % k == 0]
        raise ValueError(f"Unknown step_selection '{selection}'")
    if isinstance(selection, dict):
        mode = str(selection.get("mode", "")).lower()
        k = selection.get("k", selection.get("every"))
        offset = int(selection.get("offset", 0))
        if mode in ("", "every") or k is not None:
            if k is None:
                raise ValueError("step_selection dict requires 'k' (or 'every')")
            k = int(k)
            if k < 1:
                raise ValueError("'k' (stride) must be >=1")
            return [i for i in range(1, n_iterations + 1) if ((i - offset) % k) == 0]
    raise ValueError(f"Unsupported step_selection type: {type(selection).__name__}")


# Module-level function for parallel processing (required for pickling)
def _process_grid_point(args: Tuple) -> Tuple[int, int, float, bool]:
    """Process a single grid point for KCBS violation.

    This function must be at module level to be picklable for multiprocessing.

    Args:
        args: Tuple containing (i, j, theta, phi, U_cache,
                                classical_bound, tol, normalization_factor, warm_start,
                                detect_fixed, p, k, alpha, fixed_point_threshold, agg_mode)
            where U_cache contains only the selected step unitaries.

    Returns:
        Tuple of (i, j, normalized_violation, is_fixed_point)
    """
    import numpy as np
    from src.kcbs.optimize import kcbs_violation_result
    from src.qkt.scs_states import scs

    (
        i,
        j,
        theta_val,
        phi_val,
        U_cache,
        classical_bound,
        tol,
        normalization_factor,
        warm_start,
        detect_fixed,
        p,
        k,
        alpha,
        fixed_point_threshold,
        agg_mode,
    ) = args

    # Check if this is a fixed point (if detection is enabled)
    is_fixed = False
    if detect_fixed:
        try:
            # Import classical evolution functions
            from src.experiments.classical_phase_space import (
                spherical_to_cartesian,
                cartesian_to_spherical,
                evolve_classical_point,
            )

            # Convert to Cartesian and evolve one step
            x, y, z = spherical_to_cartesian(theta_val, phi_val)
            x_new, y_new, z_new = evolve_classical_point(x, y, z, alpha, k)
            theta_new, phi_new = cartesian_to_spherical(x_new, y_new, z_new)

            # Check if point moved significantly
            distance = np.sqrt((theta_new - theta_val) ** 2 + (phi_new - phi_val) ** 2)
            is_fixed = distance < fixed_point_threshold
        except ImportError:
            # If import fails, skip fixed point detection
            is_fixed = False

    initial_state = scs(theta_val, phi_val)

    # Track per-step raw violations (not normalized per-step)
    per_step_values: List[float] = []
    last_params = None

    for U in U_cache:
        # Evolve state
        evolved_state = U @ initial_state @ U.conj().T

        # Calculate KCBS violation
        if warm_start and last_params is not None:
            violation, params = kcbs_violation_result(
                evolved_state,
                x0=np.array(last_params) if last_params is not None else None,
            )
        else:
            violation, params = kcbs_violation_result(evolved_state)

        val = float(violation) if violation is not None else 0.0
        per_step_values.append(val)
        if params is not None:
            last_params = params

    # Aggregate according to selected mode
    agg_value = _aggregate_violations(
        per_step_values,
        classical_bound=classical_bound,
        normalization_factor=normalization_factor,
        tol=tol,
        mode=agg_mode,
    )
    return (i, j, agg_value, is_fixed)


def _get_git_short_sha(cwd: Path) -> str | None:
    """Get short git SHA for current repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
        )
        sha = out.decode().strip()
        return sha or None
    except Exception:
        return None


def _safe_json(value):
    """Safely convert value to JSON string."""
    try:
        return json.dumps(value, indent=2, sort_keys=True, default=str)
    except Exception:
        return repr(value)


def _write_markdown_log(
    data_dir: Path,
    plot_path: Path,
    params: dict,
    env: dict,
    title: str = "Average Contour Run",
) -> Path:
    """Write experiment result to markdown log file."""
    data_dir.mkdir(parents=True, exist_ok=True)

    # Create per-run markdown file name
    run_stamp = datetime.now().strftime("%m%d_%H%M")
    md_filename = f"average_contour_{run_stamp}.md"
    md_path = data_dir / md_filename

    # Get timestamp for this specific run
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Get git info
    git_sha = _get_git_short_sha(cwd=Path.cwd())

    # Format parameters and environment as JSON
    params_str = _safe_json(params)
    env_str = _safe_json(env)

    # Build relative path from markdown to image
    try:
        rel_image = os.path.relpath(plot_path, md_path.parent)
    except Exception:
        rel_image = str(plot_path)

    # Determine if this is the first entry for the run
    is_new_file = not md_path.exists()

    # Build the entry
    if is_new_file:
        # Add file header for new file
        date_str = datetime.now().strftime("%Y-%m-%d")
        header = f"""# Average Contour Results - {date_str}

Log of all average contour experiments.

---

"""
        entry = header
    else:
        # Add separator for subsequent entries
        entry = "\n---\n\n"

    # Add the experiment entry
    entry += f"""## {title} - {ts}

- **Timestamp:** {ts}
- **Plot file:** {plot_path.name}
- **Git commit:** {git_sha or "N/A"}

![Normalized KCBS Violation Contour]({rel_image})

### Parameters
```json
{params_str}
```

### Environment
```json
{env_str}
```
"""

    # Append to file
    with open(md_path, "a", encoding="utf-8") as f:
        f.write(entry)

    return md_path


def run_average_contour(cfg: RunConfig, ctx: RunContext) -> None:
    """Generate KCBS violation contour plot with normalized values.

    For each (theta, phi) point in the grid:
    1. Calculate KCBS value for each step under QKT evolution
    2. Check if value exceeds classical bound (2) up to tolerance
    3. If violated: normalize per step to [0,1] by dividing by (sqrt(5) - 2); else 0
    4. Average these normalized values over iterations
    5. Plot normalized values as contour on theta-phi grid

    Outputs are saved using unified structure:
    - results/YYYY-MM-DD/average_contour/plots/average_contour_YYYYMMDD_HHMMSS.png
    - results/YYYY-MM-DD/average_contour/data/average_contour_YYYYMMDD_HHMMSS.npz
    - results/YYYY-MM-DD/average_contour/average_contour_<MMDD_HHMM>.md (per-run)

    Uses fields from cfg.params:
      p, k, n_iterations, resolution, warm_start, warm_start_cells, tile_size, tol, workers
    """
    from src.kcbs.optimize import kcbs_violation_result
    from src.qkt.scs_states import scs
    from src.systems.qkt.unitary import U_qkt
    from src.utils.parallel import run_parallel_unordered, resolve_workers
    from tqdm import tqdm

    # Start timing
    start_time = time.time()

    # Initialize unified output manager
    output = UnifiedOutput("average_contour", Path("results"))

    # Parameters from config
    p = float(cfg.params.get("p", 0.5))
    k = float(cfg.params.get("k", 0.0))
    n_iterations = int(cfg.params.get("n_iterations", 5))
    resolution = int(cfg.params.get("resolution", cfg.n_points))
    warm_start = bool(cfg.params.get("warm_start", True))
    tol = float(cfg.params.get("tol", 1e-2))
    workers = cfg.params.get("workers")

    # Grid range parameters
    theta_range = cfg.params.get("theta_range", [0, np.pi])
    phi_range = cfg.params.get("phi_range", [-np.pi, np.pi])
    theta_points = int(cfg.params.get("theta_points", resolution))
    phi_points = int(cfg.params.get("phi_points", resolution))

    # Fixed point exclusion parameters
    exclude_fixed = bool(cfg.params.get("exclude_fixed_points", False))
    fixed_point_value = float(cfg.params.get("fixed_point_value", 0.0))
    detect_fixed = bool(cfg.params.get("detect_fixed_points", False))
    fixed_point_threshold = float(cfg.params.get("fixed_point_threshold", 0.02))

    # For classical fixed point detection (uses canonical classical map)
    alpha = p * np.pi  # Classical rotation angle

    # Constants
    CLASSICAL_BOUND = 2.0
    QUANTUM_BOUND = np.sqrt(5)
    NORMALIZATION_FACTOR = QUANTUM_BOUND - CLASSICAL_BOUND

    # Create grids
    theta = np.linspace(theta_range[0], theta_range[1], theta_points)
    phi = np.linspace(phi_range[0], phi_range[1], phi_points)

    # Initialize normalized violation matrix and fixed point mask
    normalized_violations = np.zeros((theta_points, phi_points), dtype=float)
    fixed_point_mask = np.zeros((theta_points, phi_points), dtype=bool)

    # Step selection and precompute unitary matrices for selected iterations (1-based)
    step_selection = cfg.params.get("step_selection", "all")
    step_numbers_all = _select_steps(n_iterations, step_selection)

    # Apply fractional transient window if provided
    start_fraction = float(cfg.params.get("start_fraction", 0.0))
    end_fraction = float(cfg.params.get("end_fraction", 0.0))
    # Clamp to [0,1]
    start_fraction = max(0.0, min(1.0, start_fraction))
    end_fraction = max(0.0, min(1.0, end_fraction))
    # Convert to counts on the full iteration range
    start_cut = int(np.floor(start_fraction * n_iterations))
    end_cut = int(np.floor(end_fraction * n_iterations))

    # Filter selected steps to window (1..n_iterations) excluding start/end transients
    step_numbers = [
        s
        for s in step_numbers_all
        if (s > start_cut) and (s <= max(0, n_iterations - end_cut))
    ]

    if not step_numbers:
        raise ValueError(
            "No steps selected after applying start_fraction/end_fraction and step_selection"
        )
    U_cache = [U_qkt(p, k, s) for s in step_numbers]
    n_steps_used = len(step_numbers)

    # Resolve workers
    n_workers = resolve_workers(workers)

    # Aggregation mode flag
    agg_mode = str(cfg.params.get("normalization_order", "per_step_normalize"))
    if agg_mode not in ("per_step_normalize", "average_then_normalize"):
        print(
            f"WARNING: Unknown normalization_order '{agg_mode}', defaulting to 'per_step_normalize'"
        )
        agg_mode = "per_step_normalize"

    # Compute normalized violations for all grid points
    total_points = theta_points * phi_points

    if n_workers > 1:
        # Parallel processing
        print(f"Using {n_workers} workers for parallel processing")

        # Prepare arguments for all grid points
        args = [
            (
                i,
                j,
                theta[i],
                phi[j],
                U_cache,
                CLASSICAL_BOUND,
                tol,
                NORMALIZATION_FACTOR,
                warm_start,
                detect_fixed,
                p,
                k,
                alpha,
                fixed_point_threshold,
                agg_mode,
            )
            for i in range(theta_points)
            for j in range(phi_points)
        ]

        # Process in parallel with progress bar
        with tqdm(
            total=total_points, desc="Computing KCBS violations", unit="points"
        ) as pbar:
            for i, j, value, is_fixed in run_parallel_unordered(
                _process_grid_point, args, workers=n_workers, progress=False
            ):
                if exclude_fixed and is_fixed:
                    normalized_violations[i, j] = fixed_point_value
                    fixed_point_mask[i, j] = True
                else:
                    normalized_violations[i, j] = value
                    fixed_point_mask[i, j] = is_fixed
                pbar.update(1)
    else:
        # Sequential processing
        print("Using sequential processing (1 worker)")
        with tqdm(
            total=total_points, desc="Computing KCBS violations", unit="points"
        ) as pbar:
            for i in range(theta_points):
                for j in range(phi_points):
                    th = theta[i]
                    ph = phi[j]

                    # Check if this is a fixed point (if detection is enabled)
                    is_fixed = False
                    if detect_fixed:
                        try:
                            from src.experiments.classical_phase_space import (
                                spherical_to_cartesian,
                                cartesian_to_spherical,
                                evolve_classical_point,
                            )

                            x, y, z = spherical_to_cartesian(th, ph)
                            x_new, y_new, z_new = evolve_classical_point(
                                x, y, z, alpha, k
                            )
                            theta_new, phi_new = cartesian_to_spherical(
                                x_new, y_new, z_new
                            )
                            distance = np.sqrt(
                                (theta_new - th) ** 2 + (phi_new - ph) ** 2
                            )
                            is_fixed = distance < fixed_point_threshold
                        except ImportError as e:
                            print(f"WARNING: ImportError in fixed point detection: {e}")
                            is_fixed = False
                        except Exception as e:
                            print(f"ERROR: Exception in fixed point detection: {e}")
                            is_fixed = False

                    initial_state = scs(th, ph)

                    # Track per-step raw violations (not normalized per-step)
                    per_step_values: List[float] = []
                    last_params = None

                    for U in U_cache:
                        # Evolve state
                        evolved_state = U @ initial_state @ U.conj().T

                        # Calculate KCBS violation
                        if warm_start and last_params is not None:
                            violation, params = kcbs_violation_result(
                                evolved_state,
                                x0=np.array(last_params)
                                if last_params is not None
                                else None,
                            )
                        else:
                            violation, params = kcbs_violation_result(evolved_state)

                        val = float(violation) if violation is not None else 0.0
                        per_step_values.append(val)

                        if params is not None:
                            last_params = params

                    agg_value = _aggregate_violations(
                        per_step_values,
                        classical_bound=CLASSICAL_BOUND,
                        normalization_factor=NORMALIZATION_FACTOR,
                        tol=tol,
                        mode=agg_mode,
                    )

                    # Apply fixed point handling
                    if exclude_fixed and is_fixed:
                        normalized_violations[i, j] = fixed_point_value
                        fixed_point_mask[i, j] = True
                    else:
                        normalized_violations[i, j] = agg_value
                        fixed_point_mask[i, j] = is_fixed

                    pbar.update(1)

    # Save data using unified output
    data_dict = {
        "theta": theta,
        "phi": phi,
        "normalized_violations": normalized_violations,
        "p": p,
        "k": k,
        "n_iterations": n_iterations,
        "n_iterations_used": n_steps_used,
        "step_numbers": np.array(step_numbers, dtype=int),
        "resolution": resolution,
        "classical_bound": CLASSICAL_BOUND,
        "quantum_bound": QUANTUM_BOUND,
    }

    # Add fixed point information if applicable
    if detect_fixed or exclude_fixed:
        data_dict["fixed_point_mask"] = fixed_point_mask
        data_dict["exclude_fixed_points"] = exclude_fixed
        data_dict["fixed_points_detected"] = np.sum(fixed_point_mask)

    data_path = output.save_data(**data_dict)

    # Create the plot
    fig, ax = plt.subplots(figsize=(10, 8))

    # Create contour plot
    contour = ax.contourf(
        phi, theta, normalized_violations, levels=20, cmap="viridis", extend="both"
    )

    # Add colorbar
    cbar = fig.colorbar(contour, ax=ax, label="Normalized KCBS Violation [0, 1]")
    cbar.set_label(
        "Normalized KCBS Violation\n(0 = classical, 1 = quantum bound)", fontsize=11
    )

    # Labels and title
    ax.set_xlabel("φ (phi)", fontsize=12)
    ax.set_ylabel("θ (theta)", fontsize=12)
    ax.set_title(
        f"Normalized KCBS Violation Contour\n"
        f"p={p}, k={k}, iterations={n_iterations} (used {n_steps_used})\n"
        f"window: drop {start_fraction*100:.0f}% start, {end_fraction*100:.0f}% end",
        fontsize=14,
    )

    # Set axis limits
    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0, np.pi)

    # Add grid for clarity
    ax.grid(True, alpha=0.3, linestyle="--")

    # Add ticks at important values
    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels(["-π", "-π/2", "0", "π/2", "π"])
    ax.set_yticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_yticklabels(["0", "π/4", "π/2", "3π/4", "π"])

    plt.tight_layout()

    # Save plot using unified output
    plot_path = output.save_plot(fig)

    # Calculate runtime
    runtime = time.time() - start_time

    # Prepare parameters for logging
    params = {
        "p": p,
        "k": k,
        "n_iterations": n_iterations,
        "resolution": resolution,
        "warm_start": warm_start,
        "tol": tol,
        "workers": resolve_workers(workers),
        "n_points": cfg.n_points,
        "n_trials": cfg.n_trials,
        "seed": cfg.seed,
        "exclude_fixed_points": exclude_fixed,
        "detect_fixed_points": detect_fixed,
        "fixed_point_value": fixed_point_value,
        "normalization_order": agg_mode,
        "step_selection": step_selection,
        # 'step_numbers' omitted from markdown parameters to keep reports concise
        "n_iterations_used": n_steps_used,
        "start_fraction": start_fraction,
        "end_fraction": end_fraction,
    }

    # Write to unified log
    output.append_to_log(
        title=f"Average Contour (p={p}, k={k})",
        parameters=params,
        results=None,  # Will add statistics below
        plot_path=plot_path,
        data_path=data_path,
        runtime=runtime,
    )

    # Print statistics
    non_zero = np.sum(normalized_violations > 0)
    max_val = np.max(normalized_violations)
    mean_val = (
        np.mean(normalized_violations[normalized_violations > 0]) if non_zero > 0 else 0
    )

    print(f"\nStatistics:")
    print(
        f"  Points violating classical bound: {non_zero}/{total_points} "
        f"({100 * non_zero / total_points:.1f}%)"
    )
    print(f"  Maximum normalized violation: {max_val:.4f}")
    if non_zero > 0:
        print(f"  Mean normalized violation (non-zero): {mean_val:.4f}")

    if detect_fixed or exclude_fixed:
        n_fixed = np.sum(fixed_point_mask)
        print(
            f"  Fixed points detected: {n_fixed}/{total_points} "
            f"({100 * n_fixed / total_points:.1f}%)"
        )
        if exclude_fixed:
            print(f"  Fixed points set to: {fixed_point_value}")
