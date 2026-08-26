import numpy as np

from src.publication.controls import control_unitaries
from src.systems.qkt.unitary import U_qkt


def test_control_unitaries_are_unitary_and_random_control_matches_spectrum():
    controls = control_unitaries(p=0.5, kappa=2.5, random_seed=14)
    identity = np.eye(3)
    for unitary in controls.values():
        np.testing.assert_allclose(unitary.conj().T @ unitary, identity, atol=1e-12)

    qkt_eigenvalues = np.linalg.eigvals(U_qkt(0.5, 2.5, 1))
    random_eigenvalues = np.linalg.eigvals(controls["random_matched"])
    np.testing.assert_allclose(
        np.sort_complex(random_eigenvalues),
        np.sort_complex(qkt_eigenvalues),
        atol=1e-12,
    )


def test_random_matched_control_seed_is_recordable_and_repeatable():
    first = control_unitaries(p=0.5, kappa=2.5, random_seed=3)["random_matched"]
    second = control_unitaries(p=0.5, kappa=2.5, random_seed=3)["random_matched"]
    third = control_unitaries(p=0.5, kappa=2.5, random_seed=4)["random_matched"]
    np.testing.assert_array_equal(first, second)
    assert not np.allclose(first, third)
