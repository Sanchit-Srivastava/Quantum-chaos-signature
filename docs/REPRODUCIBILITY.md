# Reproducibility notes

## Two release records

The manuscript submitted in May 2026 has four numbered figures assembled from
seven graphics. It is newer than the six-figure organization used in the first
arXiv version, so the old figure numbering should not be used here.

`reference/submitted_2026_05/` is the fixed submitted-artifact record. It contains
all seven exact graphics and the recovered full-resolution hybrid and FTLE fields.
`configs/publication/submitted_2026_05/` is a separate equation-based regeneration
record. Those configs follow the written methods while correcting numerical issues
identified during release preparation. The two records must not be treated as
pixel-identical.

| Submitted item | Calculation |
|---|---|
| Figure 1 | Global soft KCBS occupancy versus kick strength |
| Figure 2(a,c) | Classical phase portraits at κ=0.1 and 2.5 |
| Figure 2(b,d) | Mean-based hybrid fields at κ=0.1 and 2.5 |
| Figure 3 | Classical FTLE, hybrid field, and binary agreement |
| Figure 4 | Hybrid-score distributions in FTLE-regular and FTLE-chaotic regions |

The appendix also reports KCBS optimizer checks, FTLE-threshold and temporal-detector
sensitivity, and three negative controls.

## Numerical specification

The dimensionless precession parameter is `p=0.5`, giving a physical rotation of
`π/2`. The spin is `j=1`, and one Floquet step is

```text
U = exp(-i κ J_z² / 2) exp(-i π p J_y).
```

KCBS optimizations use five rank-one projectors, a quadratic adjacent-orthogonality
penalty of 1000, an analytic gradient, L-BFGS-B with `ftol=1e-6`, and independent
multi-start initializations. This method is now named `penalty_gate` explicitly in
the `submitted_2026_05` equation-reconstruction configs. The saved data keep four
quantities distinct:

- the raw KCBS sum;
- the penalized objective selected by the optimizer;
- the summed squared orthogonality residual;
- the largest adjacent direction amplitude.

The main configs reject a value when the largest amplitude exceeds `1e-3`. Its square
is the corresponding rank-one projector overlap. A rejected value is stored as
missing rather than being counted as a noncontextual state. The global score then
averages each state's valid times and averages the state means. This equals the fixed-
denominator estimator in Equation (11) only when every optimization is valid, so
paper-quality runs require a valid fraction of one.

## Candidate feasible KCBS calculation

The penalty-gate policy is not being replaced silently as the definition of the
KCBS maximum. Additional starts or tighter L-BFGS-B settings can improve numerical
residuals, but they do not impose exact feasibility.

The repository therefore includes a separate `feasible_slsqp` candidate. It keeps
the penalty optimizer as a deterministic initializer, refines each finite endpoint
with ten explicit Cartesian equality constraints, applies independent feasibility,
stationarity, rank, conditioning, and bound checks, and requires two starts to
replicate the largest accepted branch. This is a possible scientific replacement,
not a neutral cleanup of the equation-based baseline. The candidate configs and
their paired output fields are provided so that its numerical behavior and effect
on the reported field can be reviewed directly.

No submitted config has been switched to this method. Candidate configs live under
`configs/publication/candidate_feasible/`, save to separate directories, and are
marked as work in progress. Each candidate hybrid run retains matched raw and
penalized first-block initializer scores and keeps the gated `penalty_gate` field
separate from the feasible field. The paired plots show the two fields, their
difference, and the penalty-gate valid fraction. They are intended to support the
author decision about whether a full methodological replacement is warranted.

The bounded reviewer command is

```bash
MPLBACKEND=Agg python run_publication.py \
  configs/publication/smoke/kcbs_candidate_validation.yaml --overwrite
```

It checks the three Cartesian KCBS-maximizing pure benchmarks against `sqrt(5)`
within `2e-10`, the maximally mixed state against `5/3` within `2e-10`, distinct
accepted starts within `1e-8`, adjacent direction amplitudes within `1e-10`, and
serial-versus-multiprocessing arrays within `1e-10`. It produces paired plots for
kappa 0.1 and 2.5 without running a full field.

### Figure 1

- κ from 0.1 to 4.0, 100 points;
- 500 rotation-invariant coherent directions per κ;
- 100 Floquet steps;
- three KCBS starts per state and time;
- logistic center `S = 2.01` and width `0.05`;
- mean over state-time pairs when all optimizer results pass the residual cut.

### Figure 2 hybrid fields

- 200 by 200 `(theta, phi)` grid;
- 200 Floquet steps;
- five KCBS starts per state and time;
- no warm start;
- `tau_pair = tau_alt = 0.1`, `eta_alt = 0.5`;
- `K_hybrid^(mu) = R_decay mean(beta') (1 - regularity)`.

The grids include both azimuthal endpoints and all azimuths at the poles. These are the
same physical states. The release computes each repeated state once and copies the
result, preventing optimizer noise from creating a false seam or pole variation.

### Figures 3 and 4

- κ=2.5 on the same 200 by 200 grid;
- 100 transient classical steps;
- 1000 FTLE accumulation steps;
- analytic Cartesian Jacobian;
- FTLE threshold 0.05;
- median split of the hybrid field for the agreement panel.

The submitted calculation projected the accumulated derivative onto the final tangent
plane. This behavior is selected by `project_initial_tangent: false`. Setting it to
`true` restricts both the input and output to their tangent planes, which is the more
complete differential-geometric calculation but does not reproduce the submitted FTLE
field exactly.

## Recovered provenance and gaps

The submitted hybrid panels and Figures 3--4 were traced to their full-resolution
numerical arrays in the development archive. Compact copies are committed under
`reference/submitted_2026_05/data/`. Re-evaluating them gives the reported rounded
values: Spearman rho 0.53, Cohen's d 1.12, and about 71% binary agreement. The seven
graphics embedded in the submitted PDF are committed alongside them under
`reference/submitted_2026_05/figures/` with checksums.

Four parts of the original run record are incomplete:

1. The final Figure 1 PDF survives, but its numerical NPZ and log do not.
2. The classical portrait graphics survive, but the exact raw arrays and run configs do
   not. The public configs reconstruct the apparent 17 by 17, 400-step calculation and
   are marked `submitted_2026_05_reconstruction`.
3. The spectrum-matched random control's unitary or seed was not recorded. The public
   reconstruction fixes seed 0 and stores the resulting matrix in `data.npz`.
4. The exact 250 evolved states used for the submitted optimizer residual check were
   not recorded. The validation config selects a deterministic replacement sample.

The recovered submitted hybrid arrays also reveal differences between the old
generating code and the equations in the manuscript. The old run used the penalized
objective as `S`, applied a `0.02` hard offset before computing beta-prime, did not seed
optimizer starts correctly, and evaluated duplicate spherical coordinates
independently. The main public configs instead implement the stated raw-score equation
with zero beta-prime offset and deterministic starts. They also clip beta-prime to
`[0, 1]`. Consequently, a new full-resolution run is an equation-based regeneration,
not a promise of pixel-for-pixel identity with the submitted panels.

## Submitted-artifact targets

These targets validate the committed submitted fields. They are not acceptance
criteria for an equation-based regeneration until a new full-resolution baseline has
been run and reviewed.

The archived submitted fields give the following rounded checks:

| Quantity | Target |
|---|---:|
| Mean hybrid score at κ=2.5 | 0.146 |
| Spearman correlation with FTLE | 0.53 |
| Regular/chaotic Cohen's d | 1.12 |
| Median-split agreement | 71% |
| Fraction of hybrid values above 0.1 | 77% |

The submitted optimizer appendix reports 480/480 successful benchmark starts, raw
pure-state KCBS sums from 2.23680 to 2.23684, a maximally mixed value of 1.6666667,
and adjacent-overlap residuals below `2.9e-4` for the pure states and `7.6e-9` for the
mixed state. On the 250 evolved states it reports a median adjacent overlap of
`2.5e-4` and a maximum of `5.7e-4`. The validation calculation saves raw and penalized
values, success counts, and residual arrays so these statements can be checked on the
deterministic replacement sample.

The submitted FTLE-threshold sweep gives Cohen's d from 1.04 to 1.22 and agreement
from 69% to 72% over thresholds 0.03--0.10. The temporal-detector sweep gives
Spearman rho from 0.51 to 0.54 and Cohen's d from 1.03 to 1.20 over
`tau_pair=tau_alt=0.075--0.15` and `eta_alt=0.4--0.6`.

The agreement implementation classifies values equal to the hybrid median as high.
The manuscript says "above" the median; equality only matters when repeated values
occur and is recorded here to make the convention explicit.

## Result records

Each calculation writes directly to the `output_dir` named in its YAML config. The
directory contains the effective `config.yaml`, numerical `data.npz`, a compact
`summary.json`, ordinary CSV tables, and the requested PDF or PNG figures. The NPZ
contains numeric arrays only and is loaded with pickling disabled. The data fields and
CSV columns are described in [Data format](DATA_FORMAT.md).

The global sweep and main hybrid runs retain raw and penalized KCBS values,
overlaps, validity masks, and optimizer success counts at every sampled time. A
feasible candidate additionally retains its accepted feasible score, final adjacent
amplitude, starts attempted, refinement convergence, accepted-start count, and
replication spread. KKT, rank, conditioning, bound, and detailed failure quantities
remain internal acceptance checks rather than dense saved grids.

The FTLE and control calculations record the path and SHA-256 checksum of their input
NPZ in `summary.json`, preserving the link between stages. The repository commit and
pinned `requirements.txt` identify the code and software environment for a released
calculation.

A nonempty destination is reused only with `--overwrite`. Even then, the command
removes only files with the known result suffixes; it refuses a directory containing
other files or subdirectories.

The runner performs this destination validation before the numerical work. It also
checks write access and conservative disk headroom using the declared result schema.
The full 200 by 200, 200-step feasible hybrid config has a preflight estimate of
about 700 MB and requires about 1.4 GB free. These are conservative headroom
figures rather than a claim about the final compressed size.

Use `run_publication.py CONFIG --preflight-only` to print the resolved destination,
estimated result bytes, required free space, and current free space without starting
the calculation.

If a calculation finishes but fails a required completeness or plotting check, the
runner saves its numerical arrays, effective config, summary, tables, and any
available plots as a failed diagnostic bundle before raising an error. Figure-saving
errors also mark an already-written bundle as failed. The public runner does not
checkpoint unfinished trajectories, so an unexpected process or machine failure
still requires restarting that config.

For long calculations, keep `data.npz` even if only the rendered plot is used in the
manuscript. Replotting does not repeat the simulation:

```bash
python plot_results.py results/submitted_2026_05/figure_2d \
  --format pdf --format png
```

The new figures are written beside the saved data.
