# KCBS calculation

The code maximizes the Klyachko--Can--Binicioglu--Shumovsky (KCBS) sum for a
spin-1 density matrix `rho`. Five real rank-one projectors are represented by
directions in three dimensions. Adjacent projectors must be orthogonal.
Noncontextual models obey `S <= 2`, and the quantum maximum is `sqrt(5)`.

## Penalty-gate calculation

The `submitted_2026_05` equation-reconstruction configs use
`constraint_policy: penalty_gate`. The optimizer minimizes

```text
f = -(S - 1000 P),
P = sum_i |<z_i|z_(i+1)>|^2.
```

`src/kcbs/optimize.py` supplies the analytic gradient and runs deterministic
multi-start L-BFGS-B. The result keeps the raw sum, the penalized value, the
penalty, and the largest adjacent amplitude separate. Publication calculations
can reject an endpoint when this amplitude exceeds a configured gate. A rejected
value is missing, not zero.

The historical `result.value` field is the penalized value and remains unchanged
for compatibility. Finite terminal parameters are retained for each trial,
including trials that stop without a successful SciPy status. This does not alter
which endpoint the penalty optimizer selects.

```python
import numpy as np

from src.kcbs.optimize import kcbs_violation_result

rho = np.eye(3) / 3
result = kcbs_violation_result(rho, n_trials=5, seed=123)

print(result.raw_value)
print(result.penalized_value)
print(result.orthogonality_residual)
print(result.max_adjacent_overlap)
```

## Feasible SLSQP candidate

`constraint_policy: feasible_slsqp` is a candidate calculation, not the adopted
equation-based baseline. It uses the same deterministic L-BFGS-B penalty endpoints as
initializers and refines every finite endpoint in Cartesian coordinates. The
constrained problem has 15 variables, five unit-norm equalities, and five cyclic
adjacent-orthogonality equalities. The raw KCBS sum is the constrained objective;
the penalty value is never reported as a feasible score.

The candidate policy uses the following fixed criteria in the supplied configs:

- five initial starts, followed by deterministic blocks of five up to twenty;
- SLSQP `ftol=1e-12` and at most 1000 iterations;
- unit and adjacent-amplitude residuals at most `1e-10`;
- maximum KKT stationarity residual at most `1e-6`;
- full constraint-Jacobian rank and explicit conditioning guards;
- raw score no greater than `sqrt(5) + 1e-9`; and
- two distinct clean starts within `1e-8` of the largest accepted branch.

An individual start may fail. A state is valid only if the maximum is replicated
and every external check passes. A higher conditioning-flagged branch prevents
automatic acceptance of a lower replicated branch.

Refinement uses every finite penalty endpoint, including an endpoint whose
L-BFGS-B status is unsuccessful. One failed refinement does not discard other
independent starts. Only a replicated accepted branch is a feasible result; an
invalid state has a missing feasible score and an explicit false validity mask.

For feasible results, beta-prime is calculated from the raw feasible score without
broad upper clipping. A value within the `1e-9` bound tolerance may be clamped to
one as a roundoff guard. Lower truncation at zero remains part of the definition.

The saved reviewer schema keeps the matched initializer raw and penalized scores,
accepted feasible raw score, validity, initializer and feasible maximum adjacent
amplitudes, starts attempted, initializer and SLSQP convergence counts, accepted-
start count, and replication spread. Unit, KKT, rank, conditioning, and bound
diagnostics are evaluated internally for every refinement but are not written as
dense state-time grids.

## Selecting and comparing policies

The submitted configs explicitly select `penalty_gate`. Separate configs under
`configs/publication/candidate_feasible/` select `feasible_slsqp` and use different
output directories. No source-code change or history rewrite is needed to switch
between them.

A feasible hybrid run also computes matched fields from the best penalized endpoint
among the first five starts. Those starts and L-BFGS-B settings match a standalone
five-start penalty calculation with the same seed. The bundle keeps the ungated raw
and penalized initializer fields separate from the raw field after applying the
`1e-3` gate. The four-panel comparison uses that gated `penalty_gate` field, the
feasible field, their difference, and the gate-valid fraction.

The array name `adjacent_overlaps` is retained for the penalty initializer
amplitude. Candidate bundles use `feasible_adjacent_overlaps` for a selected
constrained endpoint and store a missing value when the state is invalid. Despite
the historical names, both arrays contain absolute direction overlaps
`|<z_i|z_(i+1)>|`; the rank-one projector overlap is their square.

## Reviewer validation

Run all bounded candidate checks and both paired smoke plots with

```bash
MPLBACKEND=Agg python run_publication.py \
  configs/publication/smoke/kcbs_candidate_validation.yaml --overwrite
```

The command reports the observed value and tolerance for the three Cartesian
KCBS-maximizing pure benchmarks, the maximally mixed benchmark, distinct-start
replication, adjacent-projector constraints, and serial-versus-multiprocessing
agreement. It does not run a full field or select the candidate as the paper method.
