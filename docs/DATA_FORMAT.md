# Data format

Each calculation produces an ordinary directory of files:

- `config.yaml` records the effective YAML settings, including command-line worker or
  output-directory overrides and the output preflight estimate;
- `data.npz` stores all numeric arrays and scalar parameters without pickled objects;
- `summary.json` contains compact statistics and diagnostics;
- CSV files contain the main plotted or tabulated values in long form;
- PDF and PNG files are the requested plots.

Paper workflows that require complete optimization add `paper_quality_status` to
`summary.json`. If this is `failed`, the bundle is diagnostic and the command exits
with an error after saving it.

Let `N_k`, `N_s`, `N_t`, `N_theta`, and `N_phi` denote the number of kick strengths,
sampled states, time steps, polar angles, and azimuthal angles. Scalar entries in an
NPZ have shape `()`. Large per-time floating-point arrays are stored as `float32` to
keep the result bundles manageable; the aggregate fields and summary statistics use
`float64`. Validity masks are Boolean and optimizer success counts use `int16`.

## Reading the files

NumPy reads the full data bundle directly:

```python
import numpy as np

with np.load("results/submitted_2026_05/figure_2d/data.npz",
             allow_pickle=False) as data:
    theta = data["theta"]
    phi = data["phi"]
    hybrid = data["hybrid_mean"]
```

The CSV files are convenient for table-oriented work. Pandas is not required by the
reproduction code, but it can read them in one line:

```python
import pandas as pd

curve = pd.read_csv("results/submitted_2026_05/figure_1/curve.csv")
```

## Files produced by each calculation

### Global soft occupancy (`global_soft_occupancy`)

The main NPZ entries are `kappas`, `soft_occupancy`, `stderr`, and
`optimizer_valid_fraction`, each with shape `(N_k,)`. Per-state diagnostics
`state_means`, `state_valid_fractions`, `state_max_overlaps`, and
`state_mean_penalties` have shape `(N_k, N_s)`. `sample_seeds` and
`optimizer_seeds` have shape `(N_k,)`, while `sample_theta` and `sample_phi`
have shape `(N_k, N_s)`. The per-time arrays `raw_scores`, `penalized_scores`,
`orthogonality_penalties`, `adjacent_overlaps`, `optimizer_successes`, and
`valid_mask` have shape `(N_k, N_s, N_t)`. These arrays allow the soft center,
width, and residual cutoff to be re-examined without repeating the KCBS
optimizations. Scalar entries record `p`, `n_steps`, `n_samples`,
`soft_threshold_offset`, and `soft_width`.

`curve.csv` has one row per kick strength and columns `kappa`, `soft_occupancy`,
`standard_error`, and `optimizer_valid_fraction`.

### Classical phase portrait (`classical_phase_space`)

`theta_initial` and `phi_initial` have shape `(N_g,)`, where `N_g` is the angular
grid size. `theta_trajectories` and `phi_trajectories` have shape
`(N_g**2, N_t + 1)`. Scalars record `p`, `kappa`, `grid_size`, and `n_steps`.

`trajectories.csv` has one row per trajectory and time, with columns `trajectory`,
`time`, `theta`, and `phi`.

### Hybrid field (`hybrid_phase_space`)

`theta` and `phi` have shapes `(N_theta,)` and `(N_phi,)`.
`canonical_source_mask` has shape `(N_theta, N_phi)` and marks the coordinates that
were actually calculated before the repeated poles and periodic seam were copied.
The following fields have shape `(N_theta, N_phi)` for both KCBS policies:

```text
hybrid_mean                 hybrid_std
mean_beta                   std_beta
return_mean                 return_decay
pair_strength               alt_strength
regularity                  irregularity
min_pair_diff               diff_mean
diff_std                    optimizer_success_fraction
max_adjacent_overlap        mean_penalty
```

Candidate feasible runs add these two-dimensional fields:

```text
hybrid_initializer_raw              hybrid_initializer_penalized
hybrid_penalty_gate_raw             hybrid_selected_initializer_raw
initializer_gate_valid_fraction     maximum_feasible_unit_error
maximum_feasible_kkt_stationarity   maximum_feasible_overshoot
maximum_replication_spread          mean_starts_attempted
mean_accepted_starts                mean_refinement_successes
mean_conditioning_clean_starts
```

If `store_time_series` is enabled, `beta_series`, `return_probabilities`,
`raw_scores`, `penalized_scores`, `orthogonality_penalties`,
`adjacent_overlaps`, `optimizer_successes`, and `valid_mask` have shape
`(N_theta, N_phi, N_t)`. This permits alternative thresholds and temporal
diagnostics to be evaluated without rerunning the optimizer. Scalars record
`p`, `kappa`, `n_steps`, and `resolution`.

For `penalty_gate`, `raw_scores`, `penalized_scores`,
`orthogonality_penalties`, and `adjacent_overlaps` describe the penalty-selected
endpoint. The last array contains the maximum absolute adjacent direction overlap,
an amplitude rather than its square. `max_adjacent_overlap` has the same meaning at
grid level.

For `feasible_slsqp`, the raw, penalized, penalty, and `adjacent_overlaps` arrays
instead describe the matched first-block penalty initializer retained for
comparison. The constrained raw score is stored at full `float64` precision in
`feasible_scores`; `beta_series` and `valid_mask` identify the score used by the
candidate policy. The following additional time-series arrays have the same
three-dimensional shape:

```text
unclipped_beta_series         beta_roundoff_clamped
feasible_scores
feasible_unit_errors          feasible_adjacent_overlaps
feasible_kkt_stationarity     feasible_jacobian_ranks
feasible_condition_numbers    feasible_overshoots
replication_spreads           starts_attempted
finite_endpoints              refinement_successes
accepted_starts               conditioning_clean_starts
selected_initializer_raw_scores
selected_initializer_penalized_scores
selected_initializer_adjacent_overlaps
selected_initializer_start_indices
selected_initializer_success
best_refined_start_indices    best_refined_solver_success
initializer_gate_valid_mask   failure_codes
```

The initializer success count, finite endpoint count, SLSQP success count,
numerically accepted count, and conditioning-clean count remain separate. The
selected-initializer index and status show whether the constrained branch came from
an L-BFGS-B endpoint that the baseline optimizer itself would accept.
`feasible_adjacent_overlaps` contains the selected constrained endpoint's maximum
adjacent amplitude. For an invalid point it instead accompanies the best accepted
but unreplicated branch, or the highest-score finite refinement when no branch was
accepted. The corresponding start and SLSQP status are retained as compact failure
diagnostics. `failure_codes` is decoded by the mapping saved in `summary.json`.

Candidate summaries calculate start fractions, state-time rescue, and complete-
trajectory retention from canonical grid sources only, so copied poles and seam
coordinates do not alter the denominators.

`field.csv` always has columns `theta`, `phi`, `hybrid_mean`, `mean_beta`,
`return_decay`, `regularity`, `optimizer_valid_fraction`, and
`max_adjacent_overlap`. Candidate files also include
`hybrid_initializer_raw`, `hybrid_initializer_penalized`,
`hybrid_penalty_gate_raw`, `hybrid_selected_initializer_raw`,
`initializer_gate_valid_fraction`, and
`feasible_minus_ungated_initializer_raw`. Each row is one point on the spherical
grid. Candidate runs also write a four-panel method-comparison figure showing the
ungated initializer, feasible result, difference, and gate-valid fraction.

### FTLE comparison (`ftle_comparison`)

The NPZ contains the axes `theta` and `phi`, and the `(N_theta, N_phi)` fields `ftle`
and `hybrid_mean`. The scalar keys are `p`, `kappa`, `hybrid_n_steps`,
`ftle_n_steps`, `ftle_transient`, `ftle_threshold`, and
`project_initial_tangent`. The threshold sweep is stored as
`sensitivity_ftle_thresholds`, `sensitivity_cohens_d`, and
`sensitivity_agreement_fraction`, each with the number of tested thresholds.

When temporal-detector sensitivity is requested, `detector_tau_values` and
`detector_eta_values` are the two parameter axes. `detector_spearman_rho` and
`detector_cohens_d` have shape `(N_tau, N_eta)`.

`comparison.csv` contains `theta`, `phi`, `ftle`, `hybrid_mean`, and the integer
`agreement_category`: 0 means both regular, 1 both chaotic, 2 FTLE-chaotic and
hybrid-low, and 3 FTLE-regular and hybrid-high. `threshold_sensitivity.csv` records the
threshold, Cohen's d, and agreement fraction. `detector_sensitivity.csv` records the
optional two-parameter sweep.

### Negative controls (`negative_controls`)

The common entries are the axes `theta` and `phi`, the `(N_theta, N_phi)` fields `ftle`
and `qkt_hybrid_mean`, and the scalar keys `p`, `kappa`, `hybrid_n_steps`,
`ftle_n_steps`, `ftle_transient`, `project_initial_tangent`, and
`random_unitary_seed`.

Each requested control has its own prefix. For example, `twist_only_theta` and
`twist_only_phi` are axis copies, every two-dimensional hybrid diagnostic listed
above is saved as `twist_only_<diagnostic>`, and `twist_only_unitary` is the complex
`(3, 3)` control matrix. The same pattern is used for `commuting` and
`random_matched` when they are requested.

`fields.csv` contains the coordinates, FTLE and QKT hybrid field, followed by one
`*_hybrid_mean` column for each requested control. `control_summary.csv` contains
one row per system and the statistics reported in the corresponding summary table.

### Optimizer validation (`optimizer_validation`)

For the `N_s` evolved test states, `theta`, `phi`, `times`, `raw_values`,
`penalized_values`, `max_adjacent_overlaps`, `orthogonality_residuals`, and
`successful_starts` all have shape `(N_s,)`. The NPZ also records the scalar number of
states with at least one successful start as `states_with_success`, and the overlap
summaries as `median_max_adjacent_overlap` and `maximum_max_adjacent_overlap`. Results
for the four known states are kept in `summary.json`.

`optimizer_validation.csv` exposes the evolved-state arrays as one row per state. This
calculation does not produce a figure.
