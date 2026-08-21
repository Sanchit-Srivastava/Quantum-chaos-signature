# KCBS calculation

The code maximizes the Klyachko--Can--Binicioglu--Shumovsky (KCBS) sum for a
spin-1 density matrix `rho`. Five real rank-one projectors are represented by
spherical angles. Adjacent projectors should be orthogonal, and the optimizer
minimizes

```text
f = -(S - 1000 P),
P = sum_i |<z_i|z_(i+1)>|^2.
```

Here `S` is the raw KCBS sum. Noncontextual models obey `S <= 2`, while the
quantum maximum is `sqrt(5)`.

## Implementation

- `src/kcbs/objective.py` evaluates the scalar objective.
- `src/kcbs/optimize.py` supplies its analytic gradient and runs multi-start
  L-BFGS-B.
- `src/kcbs/result.py` stores the optimum and convergence diagnostics.

Each of the five real directions uses a polar angle in `[0, pi]` and an
azimuth in `[0, 2 pi]`. `kcbs_violation_result` accepts an optional seed for
reproducible initial points. If `x0` is supplied, it is used for the first
trial only; later trials remain independent random restarts.

```python
import numpy as np

from src.kcbs.optimize import kcbs_violation_result

rho = np.eye(3) / 3
result = kcbs_violation_result(rho, n_trials=5, seed=123)

print(result.raw_value)                # unpenalized S
print(result.penalized_value)          # S - 1000 P
print(result.orthogonality_residual)   # P
print(result.max_adjacent_overlap)
```

The historical `result.value` field is the penalized value and is retained for
backward compatibility. Publication calculations select `raw_value` or
`penalized_value` explicitly and can reject solutions whose largest adjacent
overlap exceeds a configured tolerance. Failed optimizer calls are recorded as
missing values, not as zero KCBS scores.

Numba is used when available. The NumPy analytic-gradient path has the same
interface and is used as a fallback. A positive finite `ftol` is passed to every
L-BFGS-B trial; the publication configs use `1e-6`.
