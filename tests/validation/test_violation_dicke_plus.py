"""
Validation test for KCBS violation on Dicke |+> (type '1') states.

Claim: For a Dicke state of type '+', the maximum KCBS violation
should be 2.0 for any direction.

This script checks several deterministic orientations and asserts that the
optimized violation returned by the current implementation (gradient-based
kcbs_violation) is within a small tolerance of 2.0.
"""

import os
import sys
import math
import numpy as np

# Ensure project root is on sys.path for pytest and direct runs
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.core.states.basis import dicke_state
from src.kcbs.optimize import kcbs_violation


def check_dicke_plus_target2(angles, n_trials=10, tol=1e-2, seed_base=5678):
    """
    For each (theta, phi) in angles, create Dicke |+> state and verify the
    KCBS violation is within tol of 2.0.
    Returns list of (theta, phi, violation, diff) and a boolean pass flag.
    """
    target = 2.0
    results = []
    all_ok = True

    for idx, (theta, phi) in enumerate(angles):
        # Reproducible optimization starts for each orientation
        np.random.seed(seed_base + idx)

        rho = dicke_state(theta, phi, "+")
        violation, _ = kcbs_violation(rho, n_trials=n_trials)

        # In case of None (unexpected), treat as failure
        if violation is None:
            results.append((theta, phi, None, float("inf")))
            all_ok = False
            continue

        diff = abs(violation - target)
        results.append((theta, phi, violation, diff))
        if diff > tol:
            all_ok = False

    return results, all_ok


def main():
    # Deterministic orientations covering different regions
    angles = [
        (math.pi / 6, math.pi / 4),
        (math.pi / 4, math.pi / 3),
        (1.2, 2.4),
        (2.0, 0.1),
        (math.pi / 3, math.pi / 2),
        (0.7, 5.1),
    ]

    tol = 1e-2
    n_trials = 10

    print("KCBS violation test for Dicke |+> states (target = 2.0)")
    print(f"Tolerance: {tol}, Trials per optimization: {n_trials}")

    results, ok = check_dicke_plus_target2(angles, n_trials=n_trials, tol=tol)

    for theta, phi, v, d in results:
        if v is None:
            print(f"θ={theta:.4f}, φ={phi:.4f} -> violation=None, diff=NaN (FAIL)")
        else:
            status = "OK" if d <= tol else "FAIL"
            print(
                f"θ={theta:.4f}, φ={phi:.4f} -> violation={v:.8f}, diff={d:.2e} [{status}]"
            )

    if ok:
        print("\nPASS: All tested orientations are within tolerance of 2.0.")
        return 0
    else:
        print("\nFAIL: One or more orientations exceeded the allowed tolerance.")
        return 1


# Pytest entrypoint
import pytest


@pytest.mark.validation
def test_dicke_plus_violation_is_2():
    """Pytest: Dicke |+> should reach 2.0 within tolerance across angles."""
    angles = [
        (math.pi / 6, math.pi / 4),
        (math.pi / 4, math.pi / 3),
        (1.2, 2.4),
    ]
    results, ok = check_dicke_plus_target2(angles, n_trials=5, tol=1e-2)
    worst = max((d for (_, _, _, d) in results if d is not None), default=0.0)
    assert ok, (
        f"Dicke |+> violation deviates from 2.0 beyond tolerance; worst diff={worst:.3e}"
    )


if __name__ == "__main__":
    # raise SystemExit(main())
    main()
