# Contextuality as a Dynamical Signature of Chaos

Code accompanying the May 2026 manuscript by Sanchit Srivastava and Shohini
Ghose. An earlier version of the work appeared as
[arXiv:2503.13886](https://arxiv.org/abs/2503.13886) under the title "Quantum
Contextuality and Chaos in the Quantum Kicked Top." The earlier version has a
different figure organization and uses some different numerical definitions.

This repository keeps two records separate:

- `reference/submitted_2026_05/` contains the seven exact graphics used in the
  May submission and the full-resolution hybrid and FTLE fields recovered from
  those runs.
- `configs/publication/submitted_2026_05/` contains equation-based calculations
  using the parameters stated in the manuscript, deterministic optimizer
  restarts, and explicit numerical checks.

The second track addresses numerical problems found during release preparation,
so newly generated hybrid fields need not be pixel-identical to the submitted
graphics. The distinction and the remaining provenance gaps are described in
[Reproducibility notes](docs/REPRODUCIBILITY.md).

A feasible KCBS calculation is also available as a candidate method under
`configs/publication/candidate_feasible/`. It refines deterministic penalty
endpoints with explicit equality constraints but does not replace the equation-based
baseline. The submitted configs retain `penalty_gate`; the candidate configs select
`feasible_slsqp` and write to separate result directories.

## Quick start

Python 3.11--3.14 is supported.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --requirement requirements.txt
MPLBACKEND=Agg python -m pytest -q
```

Run a small example with

```bash
python run_publication.py \
  configs/publication/smoke/figure_2a_classical.yaml --overwrite
```

The smoke configs use small grids and are intended for checking the workflow.
The 200 by 200 quantum fields require many KCBS optimizations and can take
several hours, depending on the number of workers. A small `justfile` provides
shortcuts for the same setup, test, smoke, and run commands; it is optional.

## Manuscript calculations

| Manuscript item | Config |
|---|---|
| Figure 1: global soft occupancy | `figure_1_global.yaml` |
| Figure 2(a): classical, kappa=0.1 | `figure_2a_classical_kappa_0p1.yaml` |
| Figure 2(b): hybrid, kappa=0.1 | `figure_2b_hybrid_kappa_0p1.yaml` |
| Figure 2(c): classical, kappa=2.5 | `figure_2c_classical_kappa_2p5.yaml` |
| Figure 2(d): hybrid, kappa=2.5 | `figure_2d_hybrid_kappa_2p5.yaml` |
| Figures 3 and 4: FTLE comparison | `figures_3_4_ftle.yaml` |
| Appendix optimizer checks | `optimizer_validation.yaml` |
| Appendix negative controls | `negative_controls.yaml` |

All paths in the table are under `configs/publication/submitted_2026_05/`.
Figure 2 is generated as four panel files for assembly in the manuscript.

For example:

```bash
python run_publication.py \
  configs/publication/submitted_2026_05/figure_2d_hybrid_kappa_2p5.yaml
python run_publication.py \
  configs/publication/submitted_2026_05/figures_3_4_ftle.yaml
```

Figures 3 and 4 use the saved Figure 2(d) data. The negative controls use the
Figures 3--4 comparison data, so run those configs in that order. Relative
input and output paths are resolved from the repository root. Use `--workers N`
to override the value in a config. A nonempty result directory is replaced only
when `--overwrite` is given. The command-line runner limits numerical libraries
to one thread per worker so multiprocessing does not create nested thread pools.

## Results and replotting

Each run writes a plain result directory containing:

- `config.yaml`, the effective calculation settings;
- `data.npz`, the complete numerical arrays needed for analysis and replotting;
- `summary.json`, compact scientific results and, for chained calculations, the
  checksum of the input data;
- one or more CSV tables containing the main plotted or tabulated values;
- the requested PDF or PNG figures.

The files can be read with standard NumPy, JSON, YAML, and CSV tools. Their
contents and array shapes are listed in [Data format](docs/DATA_FORMAT.md).
Raw KCBS values and optimizer diagnostics are retained for the expensive quantum
runs, so thresholds and soft-counting parameters can be checked without repeating
the optimizations.
Figures can be regenerated from a saved directory without repeating the
calculation:

```bash
python plot_results.py results/submitted_2026_05/figure_2d \
  --format pdf --format png
```

The figures are written beside `data.npz`.

## Comparing the KCBS policies

The main candidate-validation interface is one bounded command:

```bash
MPLBACKEND=Agg python run_publication.py \
  configs/publication/smoke/kcbs_candidate_validation.yaml --overwrite
```

This checks three Cartesian KCBS-maximizing pure benchmark states against
`sqrt(5)`, the maximally mixed state against `5/3`, agreement between distinct
deterministic starts, adjacent-projector constraints, and serial-versus-process
agreement. The command prints every observed error beside its tolerance. It also
creates paired `penalty_gate`-versus-`feasible_slsqp` smoke plots at kappa 0.1 and
2.5 under `results/smoke/kcbs_candidate_validation/`.

The score tolerance is `2e-10`, distinct accepted starts must agree within `1e-8`,
the maximum adjacent direction amplitude must be at most `1e-10`, and serial and
multiprocessing arrays must agree within `1e-10`. The physical adjacent-projector
overlap is the square of the reported direction amplitude. Regenerate both plots
without optimization with

```bash
python plot_results.py results/smoke/kcbs_candidate_validation --format png
```

The full candidate configs for kappa 0.1 and 2.5 are under
`configs/publication/candidate_feasible/`. Switching back does not require a code
change: run the corresponding config under `submitted_2026_05/`, whose
`constraint_policy` remains `penalty_gate`. The candidate fields are work in
progress and require scientific review before they replace any paper result.

The runner checks the destination, write access, and conservative disk headroom
before starting. For a 200 by 200, 200-step feasible field, the current preflight
estimate is about 700 MB and it requires about 1.4 GB free. This is headroom, not
an expected final compressed bundle size. A calculation that finishes but fails
the paper-quality completeness or plotting checks saves a diagnostic bundle before
reporting failure. Unexpected process or machine interruption is not checkpointed
by this public runner.

Inspect the resolved destination and storage figures without starting the
calculation with

```bash
python run_publication.py \
  configs/publication/candidate_feasible/figure_2d_hybrid_kappa_2p5.yaml \
  --preflight-only
```

## Numerical definitions

The code uses a dimensionless precession parameter `p`; the physical rotation
angle is `pi*p`. Thus `p=0.5` is the `pi/2` rotation used in the manuscript. For
spin `j=1`,

```text
U = exp(-i kappa J_z^2 / 2) exp(-i pi p J_y).
```

The submitted local score is

```text
K_hybrid^(mu) = R_decay mean_t(beta'(t)) (1 - regularity_temporal).
```

The historical standard-deviation variant is also saved as `hybrid_std`, but
it is not used for the submitted Figure 2 panels. Result data record KCBS
success, penalty, and adjacent-direction-amplitude diagnostics; the physical
projector overlap is the square of that amplitude. The optimizer validation
calculation records raw and penalized values separately.
Candidate feasible runs keep initializer raw and penalized scores, the accepted
feasible raw score, validity, maximum adjacent amplitudes, and concise start and
convergence counts separate. KKT, rank, conditioning, and bound checks remain inside
the acceptance calculation instead of becoming dense output grids.

## Tests and validation

```bash
MPLBACKEND=Agg python -m pytest -q
MPLBACKEND=Agg python -m pytest -q -m validation
MPLBACKEND=Agg python run_publication.py \
  configs/publication/smoke/kcbs_candidate_validation.yaml --overwrite
```

The fast suite checks the Floquet convention, optimizer diagnostics and restart
policy, spherical-grid invariance, analytic classical Jacobian, FTLE tangent
handling, control spectra, config execution, and replotting. The committed
reference fields make the submitted 0.53 correlation, 1.12 effect size, and 71%
agreement checks executable without rerunning the multi-hour simulations.

## Repository layout

```text
configs/publication/      Full and smoke calculation configs
reference/                Exact submitted assets and recovered reference fields
src/publication/          Figure calculations, statistics, and validation
src/kcbs/                 KCBS objective and multi-start optimizer
src/systems/              Kicked-top and control unitaries
src/classical/            Classical map and analytic FTLE
tests/                    Numerical and reference validation tests
docs/                     Numerical, data-format, and provenance notes
```

## Citation

Please cite the associated paper when using this code. The versioned software
citation and Zenodo DOI will be added to `CITATION.cff` for the archived release.
