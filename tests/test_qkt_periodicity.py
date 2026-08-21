import numpy as np

from src.systems.qkt.unitary import U_qkt
from src.utils.cache import cache_registry_snapshot


def test_qkt_unitary_periodicity_and_cache_behavior():
    """The dimensionless precession parameter has period 2 for spin 1."""
    p = 0.2345
    k = 1.1
    n = 4
    base = U_qkt(p, k, n)
    shifted = U_qkt(p + 2.0, k, n)
    assert np.allclose(base, shifted), "U_qkt must be periodic under p -> p + 2"

    snap1 = cache_registry_snapshot()
    size_before = snap1.get("qkt_U_once_cache", {}).get("size")

    # Equivalent dimensionless precession values should reuse the cache key.
    for m in range(2, 6):
        _ = U_qkt(p + 2.0 * m, k, n)

    snap2 = cache_registry_snapshot()
    size_after = snap2.get("qkt_U_once_cache", {}).get("size")

    # size_after may be None if caching disabled; guard
    if size_before is not None and size_after is not None:
        assert size_after == size_before, (
            "Cache size for qkt_U_once_cache should not grow for periodic p shifts"
        )


def test_qkt_p_half_is_a_quarter_turn_about_y():
    """p=0.5 means a physical precession angle of pi/2, not p radians."""
    expected = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=complex,
    )

    actual = U_qkt(p=0.5, k=0.0, n=1)
    assert np.allclose(actual, expected, atol=1e-12)

    # A shift of 2*pi in dimensionless p is not one physical full turn.
    assert not np.allclose(actual, U_qkt(p=0.5 + 2 * np.pi, k=0.0, n=1))
