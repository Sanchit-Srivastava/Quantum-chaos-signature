# KCBS Calculation Documentation

This document explains how the repository implements the Klyachko–Can–Binicioglu–Shumovsky (KCBS) contextuality violation for spin‑1 systems, focusing on the numerical choices, data flow, and the key objects and functions in `src/kcbs/`.

## Physical Setup

- System: Spin‑1 (3‑dimensional Hilbert space). The state is a 3×3 density matrix `rho`.
- Measurements: Five rank‑1 projectors `Π_i = |z_i⟩⟨z_i|`, arranged on a cycle (a pentagram). Adjacent projectors correspond to orthogonal directions: `⟨z_i|z_{i+1}⟩ = 0` with cyclic indexing.
- KCBS sum: `S = ∑_{i=0}^4 Tr(ρ Π_i) = ∑ ⟨z_i|ρ|z_i⟩`.
- Bounds: Non‑contextual theories satisfy `S ≤ 2`. Quantum mechanics allows up to `√5 ≈ 2.236` for ideal configurations.

## Implementation Overview

- Goal: Numerically maximize `S` over five measurement directions subject to cyclic orthogonality.
- Strategy: Use an unconstrained optimizer but add a large penalty to enforce orthogonality. This turns the constrained problem into a smooth minimization in angle space.
- Entry point: Call `kcbs_violation(rho, n_trials=...)` to get a `KCBSResult` with the best `S` and the corresponding angles.

## Where Things Live

- `src/kcbs/objective.py`: Defines the scalar objective and a helper to evaluate `S` from angles.
- `src/kcbs/optimize.py`: Orchestrates multi‑start L‑BFGS‑B optimization, with an analytic gradient.
- `src/kcbs/result.py`: Dataclass capturing the outcome, diagnostics, and convenience properties.

## Parameterization of Measurements

- Each measurement direction `|z_i⟩` is treated as a real unit vector on the sphere using spherical angles
  - `θ_i ∈ [0, π]` (polar), `φ_i ∈ [0, 2π]` (azimuth).
  - Cartesian components: `z_i = (sin θ_i cos φ_i, sin θ_i sin φ_i, cos θ_i)`.
- All five directions are packed into a 10‑parameter vector `params = [θ_0..θ_4, φ_0..φ_4]`.
- Real vectors are sufficient here because the optimal KCBS configuration can be chosen real in the spin‑1 representation used.

## Objective and Penalty (objective.py)

- KCBS value from angles: `kcbs_value_from_params(rho, params)` computes the raw sum `S = ∑ ⟨z_i|ρ|z_i⟩` with no penalty.
- Optimization objective: `kcbs_objective(params, rho)` returns the negative penalized objective to be minimized:
  - Let `S(params)` be the KCBS sum.
  - Let `P(params) = ∑ |⟨z_i|z_{i+1}⟩|^2` measure cyclic overlaps.
  - Cost is `f(params) = −( S(params) − λ P(params) )` with a large weight `λ = 1000.0`.
  - Minimizing `f` encourages larger `S` while forcing adjacent directions to be orthogonal (`P → 0`).
- Performance: If Numba is available, a JIT‑compiled kernel `_kcbs_objective_kernel` computes the same scalar objective faster. Otherwise, a pure NumPy path is used.

## Analytic Gradient (optimize.py)

- Function `_objective_with_grad(params, rho)` computes both `f` and its gradient analytically.
- Why gradients: L‑BFGS‑B converges faster and more reliably with analytic derivatives than with numerical finite differences.
- Main steps:
  - Build the 5 direction vectors `z_i` and their derivatives with respect to `θ_i` and `φ_i`.
  - Compute `S` via vectorized inner products `z_i^T (ρ z_i)`.
  - Compute `P` from overlaps `⟨z_i|z_{i+1}⟩` and propagate derivatives using the chain rule.
  - Assemble the gradient for all 10 parameters: five `θ` components and five `φ` components.
- Output: Returns `(f, grad)` in the sign convention used by the minimizer.

## Optimization Orchestration (optimize.py)

- `kcbs_violation_result(rho, n_trials=3, x0=None, profile=True, use_gradient=True, seed=None)`:
  - Multi‑start: Runs `n_trials` independent optimizations with different random starting angles unless a fixed `x0` is provided.
  - Deterministic multi-start (optional): If `seed` is provided and `x0` is not provided, trial initializations use a local RNG seeded with `seed`.
    - This makes multi-start reproducible and safe under multiprocessing (parallel scheduling no longer changes which random starts are used).
  - Bounds: Enforces `θ ∈ [0, π]`, `φ ∈ [0, 2π]` via L‑BFGS‑B bounds.
  - Engine: Calls `scipy.optimize.minimize`.
    - Default path uses the analytic gradient (`jac=True`).
    - A fallback path can minimize the scalar objective without gradients (slower).
  - Trial bookkeeping: Records time per trial, function‑evaluation counts, initial points, success flags, and error summaries.
  - Best result: Chooses the trial with the largest violation `S = − result.fun` and stores its angles.
- Convenience façade:
  - `kcbs_violation(rho, n_trials=..., x0=..., seed=...)` calls the same multi-start routine and returns `KCBSResult`.
  - Aliases `kcbs_optimize` and `kcbs_violation_with_grad` map to the same implementation for discoverability.

## Result Object (result.py)

- `KCBSResult` fields you will use most:
  - `value`: Best KCBS sum `S` found (float or `None` if all trials failed).
  - `params`: The 10‑vector of angles that achieved `value` (or `None`).
  - `status`: `'ok'` if at least one trial succeeded, otherwise `'fail'`.
  - `n_trials`, `n_success`, `n_fail`: Trial counts.
  - `message`: Human‑readable summary string.
- Additional diagnostics:
  - `total_time`, per‑trial times, and helper `mean_trial_time`.
  - Function‑evaluation counts per trial, plus `median_evals` and `p95_evals` helpers.
  - `errors`: Up to three optimizer error messages collected.
- Convenience methods:
  - Tuple unpacking: `value, params = result` thanks to `__iter__`.
  - `to_dict()` and `as_dict()` for serialization.
  - `succeeded` property is `True` if `value` is not `None`.

## Data Flow Summary

- Input: `rho` (3×3 density matrix) representing your quantum state.
- Parameterization: 10 angles define five measurement directions.
- Objective: Compute `S` and penalize non‑orthogonality to form `f`.
- Optimizer: Multi‑start L‑BFGS‑B searches angle space to minimize `f`.
- Output: `KCBSResult` holding the maximum `S` found and its angles.

## Usage Examples

Basic run:
```python
import numpy as np
from src.kcbs.optimize import kcbs_violation

rho = np.eye(3) / 3.0  # maximally mixed → S ≈ 5/3 ≈ 1.6667 (no violation)
res = kcbs_violation(rho, n_trials=5)

if res.succeeded:
    print(f"KCBS value: {res.value:.6f}")
    print("Angles (θ_0..θ_4, φ_0..φ_4):", res.params)
else:
    print("KCBS optimization failed:", res.message)
```

Fix the starting point (useful for reproducibility or testing):
```python
import numpy as np
from src.kcbs.optimize import kcbs_violation

rho = np.diag([1.0, 0.0, 0.0])  # |0⟩ along z (as a simple pure state)
x0 = np.concatenate([
    np.full(5, np.pi/3),   # all θ_i start at 60°
    np.linspace(0, 2*np.pi, 5, endpoint=False)  # evenly spaced φ_i
])

res = kcbs_violation(rho, n_trials=3, x0=x0)
print(res.message)
print("Best value:", res.value)
```

Evaluate `S` for user‑chosen angles without optimization:
```python
import numpy as np
from src.kcbs.objective import kcbs_value_from_params

rho = np.eye(3) / 3.0
params = np.array([
    np.pi/2, np.pi/2, np.pi/2, np.pi/2, np.pi/2,   # θ_i
    0, 2*np.pi/5, 4*np.pi/5, 6*np.pi/5, 8*np.pi/5  # φ_i (pentagon)
])
print("S(params)=", kcbs_value_from_params(rho, params))
```

## Practical Notes and Troubleshooting

- Number of trials: Because the landscape is non‑convex, multiple random starts (`n_trials`) improve the chance of finding a near‑optimal configuration.
- Orthogonality weight `λ`: Set to `1000.0`. Larger values enforce orthogonality more strictly but can slow convergence; smaller values risk violating the constraint. The default is tuned to work well for spin‑1.
- Bounds: Angles are hard‑bounded (`θ ∈ [0, π]`, `φ ∈ [0, 2π]`) by the optimizer to avoid invalid directions.
- Speed: If Numba is present, objective evaluation can be faster; the analytic‑gradient path is already efficient.
- Reproducibility:
  - Seeding: Set the NumPy seed via `np.random.seed(seed)` before calling `kcbs_violation` to influence global random starts, or pass `seed=...` directly to `kcbs_violation_result`/`kcbs_violation` for per-call deterministic seeding.
  - Per-call deterministic seeding is the recommended approach for multiprocessing-heavy experiments where global RNG consumption depends on task ordering.
- Result interpretation: A value `S > 2` indicates contextuality. Values near `√5` suggest an ideal KCBS configuration.

## Glossary of Key Functions and Objects

- `kcbs_value_from_params(rho, params)` (in `objective.py`): Compute the raw KCBS sum `S` for given angles.
- `kcbs_objective(params, rho)` (in `objective.py`): Scalar cost `f = −(S − λP)` used by the optimizer.
- `_objective_with_grad(params, rho)` (in `optimize.py`): Analytic `(f, grad)` for L‑BFGS‑B.
- `kcbs_violation_result(rho, ...)` (in `optimize.py`): Full multi‑start optimization returning `KCBSResult`.
- `kcbs_violation(rho, ...)` (in `optimize.py`): Convenience wrapper for standard usage.
- `KCBSResult` (in `result.py`): Structured outcome with fields, helpers, and diagnostics.

## Relation to Spin and Dicke Bases

- While KCBS here is implemented directly in terms of measurement directions `z_i`, the repository also provides spin operators and Dicke bases in `src/core`. These utilities are used elsewhere (e.g., for generating states and analyzing dynamics) and are compatible with the KCBS routines:
  - `src.core.states.basis.dicke_state(theta, phi, label)` creates a rotated Dicke state density matrix.
  - `src.core.operators.spin.spin(theta, phi)` returns the spin‑1 operator along a given axis.
- You can use these helpers to define `ρ` and then pass it to `kcbs_violation` as shown above.

## Summary

- Provide a 3×3 state `ρ`.
- The code searches five measurement directions on the sphere, enforcing cyclic orthogonality via a penalty.
- It returns the maximum KCBS sum `S` found and the corresponding angles in a `KCBSResult` object, along with diagnostics useful for scientific reporting.
