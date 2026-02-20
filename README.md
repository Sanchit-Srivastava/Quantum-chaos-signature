# Contextuality and Chaos in the Quantum Kicked Top

Code accompanying the paper:

> **Contextuality and Chaos**
> Srivastava & Ghose, [arXiv:2503.13886](https://arxiv.org/abs/2503.13886)

This repository implements the numerical experiments used to study the relationship between quantum contextuality (specifically KCBS inequality violations) and quantum chaos in the Quantum Kicked Top (QKT) model at spin j=1 (qutrit).

## Quick Start

```bash
# Setup
make install

# Run a quick smoke test (~30 seconds)
make run CONFIG=configs/chaos_contextuality_std_smoke.yaml

# Run production K_std contour (resolution=500, may take hours)
make run CONFIG=configs/K_std.yaml

# Run tests
make test
```

## Paper Figures

Each figure in the paper corresponds to a specific experiment and config:

| Figure | Experiment | Config | Description |
|--------|-----------|--------|-------------|
| Classical phase space | `classical_phase_space` | `configs/classical_phase_space.yaml` | Kicked-top Poincare section |
| K_std contour | `chaos_contextuality_std` | `configs/K_std.yaml` | K_std = R_decay * std(beta') |
| Average contour | `average_contour` | `configs/average_contour.json` | Time-averaged KCBS violation |
| K_hybrid contour | `temporal_std_hybrid_chaos` | `configs/temporal_std_hybrid_chaos.yaml` | K_hybrid = K_std * (1 - regularity) |
| KCBS vs kappa | `kcbs_vs_kappa` | `configs/kcbs_vs_kappa.yaml` | Soft-binary occupancy vs kick strength |

Smoke-test configs (fast validation, low resolution) are provided with `_smoke` suffix.

## Experiments

### Contour maps over initial conditions (theta, phi)

- **`chaos_contextuality_std`** -- K_std metric: weights contextuality fluctuation by return probability decay. Production config: `configs/K_std.yaml`.
- **`temporal_std_hybrid_chaos`** -- K_hybrid metric: K_std suppressed by temporal regularity to remove period-4 pairing artifacts. Production config: `configs/temporal_std_hybrid_chaos.yaml`.
- **`average_contour`** -- Time-averaged normalized KCBS violation. Production config: `configs/average_contour.json`.
- **`classical_phase_space`** -- Classical kicked-top Poincare section for visual reference. Config: `configs/classical_phase_space.yaml`.
- **`classical_lyapunov_contour`** -- Classical Lyapunov exponent contour. Config: `configs/classical_lyapunov_contour.json`.

### Sweeps over kick strength kappa

- **`kcbs_vs_kappa`** -- KCBS contextuality vs kappa with Haar-sampled soft-binary counting. Production config: `configs/kcbs_vs_kappa.yaml`.

## Installation

### Using the Makefile

```bash
make venv       # Create .venv
make install    # Install dependencies
make test       # Run pytest suite
make clean      # Remove caches
```

### Manual Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Run any experiment
python run.py configs/<config>.yaml

# Override workers
python run.py configs/K_std.yaml --workers 4

# Serial execution (deterministic)
python run.py configs/K_std.yaml --serial

# List all experiments
python run.py --list
```

Results are saved to `results/YYYY-MM-DD/<experiment>/` with plots and data subdirectories.

## Project Structure

```
src/
  core/           # Mathematical tools, spin operators, state representations
  kcbs/           # KCBS inequality optimization (pentagon of projectors)
  systems/qkt/    # QKT Floquet unitary construction
  qkt/            # SCS states, evolution, Lyapunov/soft-binary KCBS
  experiments/    # Experiment implementations (6 modules)
  utils/          # Parallelization, caching, output management
configs/          # Production and smoke-test configurations
docs/             # Physics background, KCBS calculation details
tests/            # Unit and validation tests
```

## Key Physics

- **QKT at j=1**: Floquet unitary U = exp(-i kappa J_z^2 / 2j) * exp(-i p pi J_y), acting on a 3D Hilbert space (qutrit).
- **KCBS inequality**: Pentagon of 5 rank-1 projectors. Classical bound S <= 2, quantum maximum S = sqrt(5). Normalized violation beta' = (S - 2) / (sqrt(5) - 2).
- **K_std metric**: R_decay * std(beta'(t)), where R_decay = 1 - mean(|<psi_0|psi_t>|^2). Separates chaotic regions (high K_std) from unstable fixed points (K_std ~ 0).
- **K_hybrid metric**: K_std * (1 - regularity_temporal), where regularity detects period-4 pairing and fixed-point alternation.
- **Soft-binary counting**: Logistic-weighted indicator around S = 2 + tol, averaged over Haar-sampled initial states and time steps.

## How the Experiments Relate

The six experiments provide complementary views of contextuality and chaos:

- **Contour maps** (`chaos_contextuality_std`, `temporal_std_hybrid_chaos`, `average_contour`) fix the kick strength kappa and sweep initial conditions (theta, phi) on the Bloch sphere. `K_std` captures contextuality fluctuation weighted by return-probability decay; `K_hybrid` further suppresses period-4 pairing artifacts; `average_contour` gives the time-averaged normalized violation.
- **Classical references** (`classical_phase_space`, `classical_lyapunov_contour`) provide the Poincare section and Lyapunov exponent contour for visual comparison with the quantum contextuality landscapes.
- **Kappa sweep** (`kcbs_vs_kappa`) varies the kick strength and measures sphere-averaged contextuality via soft-binary Haar sampling, showing how the overall level of contextuality depends on the chaoticity parameter.

## Testing

```bash
make test                                    # All tests (core + KCBS + QKT)
pytest -q tests/test_core_states.py          # Single file
pytest -q -k scs_rotation                    # Single test
pytest -m validation                         # Physics validation tests
```

## Citation

If you use this code in your research, please cite:

```bibtex
@article{srivastava2025contextuality,
  title={Quantum Contextuality and Chaos in the Quantum Kicked Top},
  author={Srivastava, Sanchit and Ghose, Shohini},
  journal={arXiv preprint arXiv:2503.13886},
  year={2025}
}
```

## Development History

This repo is a subset of a larger, private repo. Please refer to `docs/HISTORY.md` for the git log of the private repo, and request the author for any specific code not in this repo that you may want to access.

## License

MIT
