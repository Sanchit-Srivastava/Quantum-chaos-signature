from __future__ import annotations

import argparse
from fractions import Fraction
from functools import reduce
from math import gcd
from typing import Iterable, Optional

import numpy as np

from .unitary import U_qkt


def _lcm(a: int, b: int) -> int:
    return a * b // gcd(a, b) if a and b else max(a, b)


def _lcm_many(ns: Iterable[int]) -> int:
    ns = list(ns)
    if not ns:
        return 1
    return reduce(_lcm, ns, 1)


def order_from_unitary(
    U: np.ndarray,
    *,
    max_den: int = 1000,
    tol: float = 1e-10,
    up_to_global_phase: bool = False,
) -> Optional[int]:
    """Compute the smallest positive N such that U**N is identity.

    The method diagonalizes U, rationalizes its eigenphases as fractions of 2π,
    then returns the LCM of denominators, validated by powering back.

    Args:
        U: Square unitary matrix (np.ndarray) to analyze.
        max_den: Maximum denominator to consider when rationalizing phases.
        tol: Numerical tolerance for unit-modulus and validation checks.
        up_to_global_phase: If True, treat identity up to a global phase.

    Returns:
        N if a finite order is detected within the provided bounds; otherwise None.
    """
    if U.ndim != 2 or U.shape[0] != U.shape[1]:
        raise ValueError("U must be a square matrix")

    # Eigendecomposition
    w, _ = np.linalg.eig(U)

    # Check approximate unitarity: eigenvalues should be on unit circle
    if not np.allclose(np.abs(w), 1.0, atol=tol):
        return None

    # Phases in [0, 2π)
    phases = np.mod(np.angle(w), 2 * np.pi)

    # Optionally remove a global phase
    if up_to_global_phase and phases.size > 0:
        phases = np.mod(phases - phases[0], 2 * np.pi)

    # Rationalize r_j = φ_j / (2π)
    rs = phases / (2 * np.pi)
    dens: list[int] = []
    for r in rs:
        r = float(r % 1.0)
        frac = Fraction(r).limit_denominator(max_den)
        if abs(r - (frac.numerator / frac.denominator)) > (tol / (2 * np.pi)):
            return None
        if frac.denominator != 1:
            dens.append(frac.denominator)

    N = _lcm_many(dens)
    if N <= 0:
        N = 1

    # Validate U**N ≈ I (optionally modulo global phase)
    U_N = np.linalg.matrix_power(U, int(N))
    I = np.eye(U.shape[0], dtype=U.dtype)

    if up_to_global_phase:
        # Estimate and divide out global phase of U_N
        tr = np.trace(U_N) / U.shape[0]
        if tr != 0:
            U_N = U_N / (tr / abs(tr))

    if np.allclose(U_N, I, atol=10 * tol):
        return int(N)
    return None


def find_order_qkt(
    p: float,
    k: float,
    *,
    max_den: int = 1000,
    tol: float = 1e-10,
    up_to_global_phase: bool = False,
) -> Optional[int]:
    """Return the smallest N with U_qkt(p,k,1)**N = I (within tolerance).

    This constructs the single-kick unitary for the quantum kicked top and
    delegates to :func:`order_from_unitary`.
    """
    U_once = U_qkt(p, k, 1)
    return order_from_unitary(
        U_once,
        max_den=max_den,
        tol=tol,
        up_to_global_phase=up_to_global_phase,
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute order N s.t. U^N = I for QKT.")
    p.add_argument(
        "--p",
        type=float,
        required=True,
        help="Rotation parameter p (unitary uses π * p)",
    )
    p.add_argument("--k", type=float, required=True, help="Kick strength k")
    p.add_argument(
        "--max-den", type=int, default=1000, help="Max denominator for rationalization"
    )
    p.add_argument("--tol", type=float, default=1e-10, help="Numerical tolerance")
    p.add_argument(
        "--projective", action="store_true", help="Treat identity up to global phase"
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    N = find_order_qkt(
        p=args.p,
        k=args.k,
        max_den=args.max_den,
        tol=args.tol,
        up_to_global_phase=args.projective,
    )
    if N is None:
        print("None")
        return 1
    print(N)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
