import numpy as np

from src.systems.qkt import find_order_qkt


def test_qkt_order_k0_simple_cases():
    # k=0 reduces to a pure rotation: U = exp(-i π p S_y)
    # With S_y eigenvalues in {+1, 0, -1}, order is minimal N s.t. N p ∈ 2Z
    k = 0.0

    # p = 1 -> N = 2
    assert find_order_qkt(1.0, k, max_den=64, tol=1e-12) == 2

    # p = 2 -> N = 1
    assert find_order_qkt(2.0, k, max_den=64, tol=1e-12) == 1

    # p = 0.5 -> N = 4
    assert find_order_qkt(0.5, k, max_den=64, tol=1e-12) == 4

    # p = 3/2 -> N = 4 (since 1.5 * N ∈ 2Z -> N multiple of 4)
    assert find_order_qkt(1.5, k, max_den=64, tol=1e-12) == 4
