"""Focused checks for the analytic classical kicked-top FTLE."""

from __future__ import annotations

import numpy as np
import pytest

from src.classical.ftle import (
    _tangent_projection,
    classical_jacobian,
    classical_map_step,
    ftle_single_point,
)


def _sphere_point(theta: float, phi: float) -> np.ndarray:
    return np.array(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ],
        dtype=float,
    )


def _map_array(
    point: np.ndarray, alpha: float, kappa: float
) -> np.ndarray:
    return np.asarray(
        classical_map_step(*point, alpha, kappa),
        dtype=float,
    )


def _finite_difference_jacobian(
    point: np.ndarray,
    alpha: float,
    kappa: float,
    step: float = 1.0e-7,
) -> np.ndarray:
    columns = []
    for direction in np.eye(3):
        forward = _map_array(point + step * direction, alpha, kappa)
        backward = _map_array(point - step * direction, alpha, kappa)
        columns.append((forward - backward) / (2.0 * step))
    return np.column_stack(columns)


@pytest.mark.parametrize(
    ("theta", "phi", "alpha", "kappa"),
    [
        (0.7, -1.1, np.pi / 2.0, 2.5),
        (1.2, 0.4, 0.37, 0.8),
        (2.2, 2.0, 1.1, 4.0),
    ],
)
def test_classical_jacobian_matches_central_finite_difference(
    theta: float,
    phi: float,
    alpha: float,
    kappa: float,
) -> None:
    """The Cartesian analytic derivative agrees away from angular poles."""
    point = _sphere_point(theta, phi)

    analytic = classical_jacobian(*point, alpha, kappa)
    numerical = _finite_difference_jacobian(point, alpha, kappa)

    np.testing.assert_allclose(analytic, numerical, rtol=2.0e-8, atol=2.0e-8)


def test_tangent_projection_and_jacobian_preserve_tangency() -> None:
    point = _sphere_point(theta=1.1, phi=-0.6)
    alpha = np.pi / 2.0
    kappa = 2.5
    projection = _tangent_projection(point)

    np.testing.assert_allclose(projection, projection.T, atol=1.0e-14)
    np.testing.assert_allclose(projection @ projection, projection, atol=1.0e-14)
    np.testing.assert_allclose(projection @ point, 0.0, atol=1.0e-14)
    assert np.linalg.matrix_rank(projection, tol=1.0e-12) == 2

    tangent = projection @ np.array([0.3, -0.8, 0.5])
    final_point = _map_array(point, alpha, kappa)
    mapped_tangent = classical_jacobian(*point, alpha, kappa) @ tangent

    assert np.dot(final_point, mapped_tangent) == pytest.approx(
        0.0, abs=2.0e-13
    )


@pytest.mark.parametrize(
    ("theta", "phi"),
    [
        (0.0, 0.0),
        (np.pi, 1.3),
        (np.pi / 2.0, -np.pi),
        (1.1, 0.7),
    ],
)
def test_ftle_is_finite_including_at_coordinate_poles(
    theta: float, phi: float
) -> None:
    value = ftle_single_point(
        theta=theta,
        phi=phi,
        alpha=np.pi / 2.0,
        kappa=2.5,
        n_steps=12,
        transient=3,
    )

    assert np.isfinite(value)


@pytest.mark.parametrize("alpha", [0.0, 0.37, np.pi / 2.0, np.pi])
def test_zero_kick_has_zero_ftle(alpha: float) -> None:
    """At kappa=0 the map is a rigid rotation and has no stretching."""
    for theta, phi in [(0.2, -2.0), (1.1, 0.7), (2.4, 2.2)]:
        value = ftle_single_point(
            theta=theta,
            phi=phi,
            alpha=alpha,
            kappa=0.0,
            n_steps=25,
            transient=7,
        )
        assert value == pytest.approx(0.0, abs=2.0e-15)


def test_ftle_restricts_initial_and_final_tangent_planes() -> None:
    theta = 1.1
    phi = 0.7
    alpha = np.pi / 2.0
    kappa = 2.5
    n_steps = 10

    initial = _sphere_point(theta, phi)
    point = initial.copy()
    accumulated = np.eye(3)
    for _ in range(n_steps):
        accumulated = (
            classical_jacobian(*point, alpha, kappa) @ accumulated
        )
        point = _map_array(point, alpha, kappa)
        point /= np.linalg.norm(point)

    restricted = (
        _tangent_projection(point)
        @ accumulated
        @ _tangent_projection(initial)
    )
    sigma_max = np.linalg.svd(restricted, compute_uv=False)[0]
    expected = np.log(sigma_max) / n_steps

    actual = ftle_single_point(
        theta=theta,
        phi=phi,
        alpha=alpha,
        kappa=kappa,
        n_steps=n_steps,
        project_initial=True,
    )

    assert actual == pytest.approx(expected, rel=1.0e-12, abs=1.0e-12)

    submitted = ftle_single_point(
        theta=theta,
        phi=phi,
        alpha=alpha,
        kappa=kappa,
        n_steps=n_steps,
        project_initial=False,
    )
    assert submitted != pytest.approx(expected, rel=1.0e-6, abs=1.0e-6)
