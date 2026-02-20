import math
import numpy as np

from src.systems.qkt.unitary import U_qkt
from src.utils.cache import cache_registry_snapshot


def test_qkt_unitary_periodicity_and_cache_behavior():
    """U_qkt should be 2π-periodic in p and reuse cache entries.

    We call U_qkt with p and p + 2π and assert matrices match. Then we
    call multiple shifted values p + 2π*m and ensure cache size for the
    corresponding qkt_U_once_cache does not grow after first population.
    """
    p = 0.2345
    k = 1.1
    n = 4
    base = U_qkt(p, k, n)
    shifted = U_qkt(p + 2 * math.pi, k, n)
    assert np.allclose(base, shifted), "U_qkt must be periodic in p"

    snap1 = cache_registry_snapshot()
    size_before = snap1.get("qkt_U_once_cache", {}).get("size")

    # Invoke with additional wrapped angles; should reuse cache key
    for m in range(2, 6):
        _ = U_qkt(p + 2 * math.pi * m, k, n)

    snap2 = cache_registry_snapshot()
    size_after = snap2.get("qkt_U_once_cache", {}).get("size")

    # size_after may be None if caching disabled; guard
    if size_before is not None and size_after is not None:
        assert size_after == size_before, (
            "Cache size for qkt_U_once_cache should not grow for periodic p shifts"
        )
