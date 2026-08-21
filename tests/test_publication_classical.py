import numpy as np

from src.classical.ftle import classical_map_step
from src.publication.classical import classical_trajectory_grid


def test_quarter_turn_map_matches_manuscript_equations():
    point = np.array([0.31, -0.42, 0.851])
    point = point / np.linalg.norm(point)
    x, y, z = point
    kappa = 2.5
    actual = classical_map_step(x, y, z, np.pi / 2.0, kappa)
    expected = (
        z * np.cos(kappa * x) + y * np.sin(kappa * x),
        y * np.cos(kappa * x) - z * np.sin(kappa * x),
        -x,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-14)


def test_classical_trajectory_grid_shape_and_sphere_bounds():
    result = classical_trajectory_grid(p=0.5, kappa=0.1, grid_size=4, n_steps=5)
    assert result["theta_trajectories"].shape == (16, 6)
    assert result["phi_trajectories"].shape == (16, 6)
    assert np.all((0.0 <= result["theta_trajectories"]) & (result["theta_trajectories"] <= np.pi))
    assert np.all((-np.pi <= result["phi_trajectories"]) & (result["phi_trajectories"] <= np.pi))
