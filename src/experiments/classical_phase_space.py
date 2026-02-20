"""Classical phase space evolution for the Quantum Kicked Top.

This experiment generates phase space plots showing the classical dynamics
of the QKT system. For a grid of initial conditions (theta, phi), it evolves
each point under the classical kicked top map and plots the trajectories.

The classical QKT map evolution equations are:
1. Rotation: Apply rotation by angle alpha around y-axis
2. Kick: Apply nonlinear kick dependent on z-component raised to power (p-1)

The resulting plot shows the classical phase space structure including
fixed points, periodic orbits, and chaotic regions.

The stroboscopic phase space can be rendered either on the (phi, theta)
plane or directly on the unit sphere (the natural classical phase space).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Tuple, Any
from datetime import datetime
import time

from src.config import RunConfig
from src.run_context import RunContext
from src.utils.unified_output import UnifiedOutput

__all__ = ["run_classical_phase_space"]

# Fixed exponent used for the z-component in the classical kick term.
# The kick angle is computed as k * z_rot**CLASSICAL_Z_EXPONENT.
CLASSICAL_Z_EXPONENT: int = 1


def _normalize_plot_geometry(value: object) -> str:
    """Normalize plot geometry option.

    Accepts a small set of aliases to keep configs ergonomic.
    """

    if value is None:
        return "plane"
    if isinstance(value, bool):
        return "sphere" if value else "plane"

    s = str(value).strip().lower()
    aliases = {
        "plane": "plane",
        "flat": "plane",
        "2d": "plane",
        "rect": "plane",
        "sphere": "sphere",
        "spherical": "sphere",
        "3d": "sphere",
    }
    if s in aliases:
        return aliases[s]

    raise ValueError(
        "Invalid plot_geometry for classical_phase_space: "
        f"{value!r} (expected 'plane' or 'sphere')"
    )


def _draw_unit_sphere_wireframe(
    ax: Any,
    *,
    n_longitude: int = 24,
    n_latitude: int = 12,
    color: str = "0.7",
    alpha: float = 0.18,
    linewidth: float = 0.6,
) -> None:
    """Draw a light unit-sphere wireframe on a 3D axis."""

    u = np.linspace(0.0, 2.0 * np.pi, int(max(4, n_longitude)))
    v = np.linspace(0.0, np.pi, int(max(3, n_latitude)))
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_wireframe(
        x,
        y,
        z,
        rstride=1,
        cstride=1,
        color=color,
        alpha=float(alpha),
        linewidth=float(linewidth),
    )


def _draw_unit_sphere_surface(
    ax: Any,
    *,
    n_longitude: int = 80,
    n_latitude: int = 40,
    color: str = "0.93",
    alpha: float = 1.0,
    shade: bool = True,
) -> None:
    """Draw an (opaque) unit-sphere surface on a 3D axis."""

    u = np.linspace(0.0, 2.0 * np.pi, int(max(12, n_longitude)))
    v = np.linspace(0.0, np.pi, int(max(6, n_latitude)))
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_surface(
        x,
        y,
        z,
        rstride=1,
        cstride=1,
        color=str(color),
        alpha=float(alpha),
        linewidth=0.0,
        antialiased=True,
        shade=bool(shade),
        edgecolor="none",
    )


def _draw_sphere_silhouette(
    ax: Any,
    *,
    elev: float,
    azim: float,
    color: str = "0.3",
    alpha: float = 0.6,
    linewidth: float = 1.5,
    n_points: int = 200,
) -> None:
    """Draw a silhouette rim of the unit sphere as seen from the given viewpoint.

    This creates a clean circular outline that helps viewers understand
    the 3D sphere without occluding the trajectories.
    """
    # Convert view angles to radians
    elev_rad = np.radians(elev)
    azim_rad = np.radians(azim)

    # The silhouette is a great circle perpendicular to the view direction
    # View direction vector (pointing from viewer toward origin)
    view_x = np.cos(elev_rad) * np.cos(azim_rad)
    view_y = np.cos(elev_rad) * np.sin(azim_rad)
    view_z = np.sin(elev_rad)

    # Create two orthogonal vectors in the plane perpendicular to view direction
    # First, find a vector not parallel to view direction
    if abs(view_z) < 0.9:
        up = np.array([0.0, 0.0, 1.0])
    else:
        up = np.array([1.0, 0.0, 0.0])

    view_vec = np.array([view_x, view_y, view_z])
    # Gram-Schmidt to get orthogonal vectors
    v1 = up - np.dot(up, view_vec) * view_vec
    v1 = v1 / np.linalg.norm(v1)
    v2 = np.cross(view_vec, v1)

    # Parametrize the great circle (silhouette)
    t = np.linspace(0, 2 * np.pi, n_points)
    circle_x = v1[0] * np.cos(t) + v2[0] * np.sin(t)
    circle_y = v1[1] * np.cos(t) + v2[1] * np.sin(t)
    circle_z = v1[2] * np.cos(t) + v2[2] * np.sin(t)

    ax.plot(
        circle_x,
        circle_y,
        circle_z,
        color=color,
        alpha=alpha,
        linewidth=linewidth,
        zorder=1,
    )


def _draw_axis_indicator(
    ax: Any,
    *,
    elev: float,
    azim: float,
    position: str = "lower_left",
    length: float = 0.35,
    arrow_alpha: float = 0.9,
    label_fontsize: int = 10,
    show_labels: bool = True,
) -> None:
    """Draw a small x,y,z axis indicator in a corner of the 3D plot.

    Args:
        ax: The 3D axes object
        elev: View elevation angle in degrees
        azim: View azimuth angle in degrees
        position: Corner position - 'lower_left', 'lower_right', 'upper_left', 'upper_right'
        length: Length of each axis arrow (as fraction of axis limits)
        arrow_alpha: Transparency of arrows
        label_fontsize: Font size for axis labels
        show_labels: Whether to show x,y,z labels
    """
    # Get axis limits to determine scale
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    zlim = ax.get_zlim()

    # Calculate offset based on position - placed outside the sphere (radius ~1.0)
    offset_map = {
        "lower_left": (-1.25, -1.25, -1.25),
        "lower_right": (1.25, -1.25, -1.25),
        "upper_left": (-1.25, -1.25, 1.25),
        "upper_right": (1.25, -1.25, 1.25),
    }
    base_x, base_y, base_z = offset_map.get(position, (-1.25, -1.25, -1.25))

    # Scale length to axis range
    scale = (xlim[1] - xlim[0]) * length

    # Colors for each axis (RGB for XYZ)
    colors = {"x": "#E24A33", "y": "#348ABD", "z": "#188487"}

    # Draw arrows using quiver
    for axis, direction, color in [
        ("x", (1, 0, 0), colors["x"]),
        ("y", (0, 1, 0), colors["y"]),
        ("z", (0, 0, 1), colors["z"]),
    ]:
        ax.quiver(
            base_x,
            base_y,
            base_z,
            direction[0] * scale,
            direction[1] * scale,
            direction[2] * scale,
            color=color,
            alpha=arrow_alpha,
            arrow_length_ratio=0.25,
            linewidth=2.0,
        )

        # Add labels
        if show_labels:
            label_offset = 1.3  # Position label slightly beyond arrow tip
            ax.text(
                base_x + direction[0] * scale * label_offset,
                base_y + direction[1] * scale * label_offset,
                base_z + direction[2] * scale * label_offset,
                axis,
                fontsize=label_fontsize,
                color=color,
                ha="center",
                va="center",
                fontweight="bold",
            )


def _compute_depth_alphas(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    elev: float,
    azim: float,
    alpha_front: float = 1.0,
    alpha_back: float = 0.1,
) -> np.ndarray:
    """Compute per-point alpha values based on depth from viewpoint.

    Points facing the viewer get alpha_front, points facing away get alpha_back,
    with smooth interpolation in between.

    Args:
        x, y, z: Cartesian coordinates (can be 1D or 2D arrays)
        elev: Elevation angle in degrees
        azim: Azimuth angle in degrees
        alpha_front: Alpha for front-facing points
        alpha_back: Alpha for back-facing points

    Returns:
        Array of alpha values with same shape as input
    """
    # View direction vector (from origin toward viewer)
    elev_rad = np.radians(elev)
    azim_rad = np.radians(azim)
    view_x = np.cos(elev_rad) * np.cos(azim_rad)
    view_y = np.cos(elev_rad) * np.sin(azim_rad)
    view_z = np.sin(elev_rad)

    # For points on unit sphere, the normal at each point is just (x, y, z)
    # Dot product with view direction gives cosine of angle
    # +1 means facing viewer, -1 means facing away
    dot = x * view_x + y * view_y + z * view_z

    # Map from [-1, 1] to [alpha_back, alpha_front]
    # dot=1 -> alpha_front, dot=-1 -> alpha_back
    t = (dot + 1.0) / 2.0  # Now in [0, 1]
    alphas = alpha_back + t * (alpha_front - alpha_back)

    return alphas


def _filter_hemisphere(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    hemisphere: str,
    elev: float,
    azim: float,
) -> np.ndarray:
    """Return a boolean mask for points in the specified hemisphere.

    Args:
        x, y, z: Cartesian coordinates
        hemisphere: "front" (facing viewer), "back", "upper" (z>0),
                    "lower" (z<0), or "all"
        elev, azim: View angles in degrees (used for front/back)

    Returns:
        Boolean mask array
    """
    hemisphere = hemisphere.strip().lower()

    if hemisphere in ("all", "none", ""):
        return np.ones_like(x, dtype=bool)

    if hemisphere == "upper":
        return z >= 0

    if hemisphere == "lower":
        return z <= 0

    if hemisphere in ("front", "back"):
        elev_rad = np.radians(elev)
        azim_rad = np.radians(azim)
        view_x = np.cos(elev_rad) * np.cos(azim_rad)
        view_y = np.cos(elev_rad) * np.sin(azim_rad)
        view_z = np.sin(elev_rad)

        dot = x * view_x + y * view_y + z * view_z
        if hemisphere == "front":
            return dot >= 0
        else:
            return dot < 0

    raise ValueError(f"Unknown hemisphere filter: {hemisphere!r}")


def _plot_phase_space_plane(
    *,
    phi_points: np.ndarray,
    theta_points: np.ndarray,
    initial_phi: np.ndarray | None,
    initial_theta: np.ndarray | None,
    plot_initial: bool,
    marker_size: float,
    marker_alpha: float,
    p: float,
    alpha: float,
    k: float,
):
    fig, ax = plt.subplots(figsize=(12, 8))

    if plot_initial and initial_phi is not None and initial_theta is not None:
        ax.scatter(
            initial_phi,
            initial_theta,
            c="blue",
            s=20,
            alpha=0.8,
            label="Initial conditions",
            zorder=2,
        )

    ax.scatter(
        phi_points,
        theta_points,
        c="red",
        s=float(marker_size),
        alpha=float(marker_alpha),
        label="Evolved points",
        zorder=1,
    )

    ax.set_xlim(-np.pi, np.pi)
    ax.set_ylim(0, np.pi)
    ax.set_xlabel(r"$\phi$", fontsize=20, fontweight="bold")
    ax.set_ylabel(r"$\theta$", fontsize=20, fontweight="bold")

    title = (
        f"Classical Phase Space of QKT (plane)\n"
        f"$p$ = {p}, $\\kappa$ = {k}, $\\alpha$ = {alpha:.3f}"
    )
    ax.set_title(title, fontsize=16, fontweight="bold")

    ax.set_xticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
    ax.set_xticklabels([r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"], fontsize=14)
    ax.set_yticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_yticklabels(
        ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"], fontsize=14
    )

    ax.grid(True, alpha=0.3, linestyle="--")
    if plot_initial and initial_phi is not None and initial_theta is not None:
        ax.legend(loc="upper right", fontsize=12)

    fig.tight_layout()
    return fig


def _plot_phase_space_sphere(
    *,
    phi_traj: np.ndarray,
    theta_traj: np.ndarray,
    grid_size: int,
    initial_phi: np.ndarray | None,
    initial_theta: np.ndarray | None,
    plot_initial: bool,
    p: float,
    alpha: float,
    k: float,
    sphere_style: str,
    sphere_grid_stride: int,
    sphere_cmap: str,
    point_size: float,
    point_alpha: float,
    line_width: float,
    line_alpha: float,
    wireframe: bool,
    wireframe_alpha: float,
    wireframe_n_longitude: int,
    wireframe_n_latitude: int,
    surface: bool,
    surface_color: str,
    surface_alpha: float,
    surface_shade: bool,
    surface_n_longitude: int,
    surface_n_latitude: int,
    traj_radius_offset: float,
    view_elev: float,
    view_azim: float,
    view_layout: str,
    ortho: bool,
    # Silhouette and depth shading options
    silhouette: bool = False,
    silhouette_color: str = "0.3",
    silhouette_alpha: float = 0.6,
    silhouette_linewidth: float = 1.5,
    depth_shading: bool = False,
    depth_alpha_front: float = 1.0,
    depth_alpha_back: float = 0.1,
    hemisphere_filter: str = "all",
    # Axis indicator options
    axis_indicator: bool = True,
    axis_indicator_position: str = "lower_left",
    axis_indicator_length: float = 0.35,
):
    # Shape assumptions: phi_traj, theta_traj are (n_traj, n_steps)
    if phi_traj.ndim != 2 or theta_traj.ndim != 2:
        raise ValueError("Sphere plot requires 2D trajectory arrays")

    stride = int(max(1, sphere_grid_stride))
    sel = [
        i * grid_size + j
        for i in range(0, int(grid_size), stride)
        for j in range(0, int(grid_size), stride)
    ]
    sel_idx = np.asarray(sel, dtype=int)

    phi_sel = phi_traj[sel_idx]
    theta_sel = theta_traj[sel_idx]

    # Convert selected trajectories to Cartesian on unit sphere
    r = 1.0 + float(traj_radius_offset)
    x_sel = r * (np.sin(theta_sel) * np.cos(phi_sel))
    y_sel = r * (np.sin(theta_sel) * np.sin(phi_sel))
    z_sel = r * (np.cos(theta_sel))

    # Colors per selected trajectory
    cmap = plt.get_cmap(str(sphere_cmap))
    n_sel = int(x_sel.shape[0])
    if n_sel <= 1:
        colors = [cmap(0.0)]
    else:
        colors = [cmap(t) for t in np.linspace(0.0, 1.0, n_sel, endpoint=False)]

    sphere_style_norm = str(sphere_style).strip().lower()
    if sphere_style_norm not in {"points", "lines", "both"}:
        raise ValueError(
            "Invalid sphere_style for classical_phase_space: "
            f"{sphere_style!r} (expected 'points', 'lines', or 'both')"
        )

    layout = str(view_layout).strip().lower()
    if layout in {"", "none"}:
        layout = "single"
    if layout not in {"single", "dual", "quad"}:
        raise ValueError(
            "Invalid sphere_view_layout for classical_phase_space: "
            f"{view_layout!r} (expected 'single', 'dual', or 'quad')"
        )

    if layout == "single":
        fig = plt.figure(figsize=(8.5, 7.0))
        axes = [fig.add_subplot(1, 1, 1, projection="3d")]
        views = [(float(view_elev), float(view_azim))]
    elif layout == "dual":
        fig = plt.figure(figsize=(12.5, 6.0))
        axes = [
            fig.add_subplot(1, 2, 1, projection="3d"),
            fig.add_subplot(1, 2, 2, projection="3d"),
        ]
        views = [
            (float(view_elev), float(view_azim)),
            (float(view_elev), float(view_azim) + 180.0),
        ]
    else:
        fig = plt.figure(figsize=(12.0, 10.0))
        axes = [
            fig.add_subplot(2, 2, 1, projection="3d"),
            fig.add_subplot(2, 2, 2, projection="3d"),
            fig.add_subplot(2, 2, 3, projection="3d"),
            fig.add_subplot(2, 2, 4, projection="3d"),
        ]
        base_az = float(view_azim)
        views = [
            (float(view_elev), base_az),
            (float(view_elev), base_az + 90.0),
            (float(view_elev), base_az + 180.0),
            (float(view_elev), base_az + 270.0),
        ]

    # Normalize hemisphere filter
    hemisphere_filter_norm = str(hemisphere_filter).strip().lower()

    for idx_ax, ax in enumerate(axes):
        ax3d: Any = ax
        current_elev, current_azim = views[idx_ax]

        if ortho and hasattr(ax3d, "set_proj_type"):
            try:
                ax3d.set_proj_type("ortho")
            except Exception:
                pass

        if surface:
            _draw_unit_sphere_surface(
                ax3d,
                n_longitude=int(surface_n_longitude),
                n_latitude=int(surface_n_latitude),
                color=str(surface_color),
                alpha=float(surface_alpha),
                shade=bool(surface_shade),
            )

        if wireframe:
            _draw_unit_sphere_wireframe(
                ax3d,
                n_longitude=int(wireframe_n_longitude),
                n_latitude=int(wireframe_n_latitude),
                alpha=float(wireframe_alpha),
            )

        # Draw silhouette rim if enabled (after surface/wireframe, before trajectories)
        if silhouette:
            _draw_sphere_silhouette(
                ax3d,
                elev=current_elev,
                azim=current_azim,
                color=str(silhouette_color),
                alpha=float(silhouette_alpha),
                linewidth=float(silhouette_linewidth),
            )

        # Draw axis indicator
        if axis_indicator:
            _draw_axis_indicator(
                ax3d,
                elev=current_elev,
                azim=current_azim,
                position=axis_indicator_position,
                length=axis_indicator_length,
            )

        for t_idx in range(n_sel):
            c = colors[t_idx]
            x_traj = x_sel[t_idx]
            y_traj = y_sel[t_idx]
            z_traj = z_sel[t_idx]

            # Apply hemisphere filter if specified
            if hemisphere_filter_norm not in ("all", "none", ""):
                mask = _filter_hemisphere(
                    x_traj,
                    y_traj,
                    z_traj,
                    hemisphere_filter_norm,
                    current_elev,
                    current_azim,
                )
                x_traj = x_traj[mask]
                y_traj = y_traj[mask]
                z_traj = z_traj[mask]

                if len(x_traj) == 0:
                    continue

            if sphere_style_norm in {"lines", "both"}:
                if depth_shading:
                    # For lines with depth shading, we need to plot segments
                    # with varying alpha. This is expensive, so we use a simpler
                    # approach: plot the full line with average alpha
                    avg_alpha = _compute_depth_alphas(
                        x_traj,
                        y_traj,
                        z_traj,
                        current_elev,
                        current_azim,
                        depth_alpha_front,
                        depth_alpha_back,
                    ).mean()
                    ax3d.plot(
                        x_traj,
                        y_traj,
                        z_traj,
                        color=c,
                        linewidth=float(line_width),
                        alpha=float(avg_alpha * line_alpha),
                    )
                else:
                    ax3d.plot(
                        x_traj,
                        y_traj,
                        z_traj,
                        color=c,
                        linewidth=float(line_width),
                        alpha=float(line_alpha),
                    )

            if sphere_style_norm in {"points", "both"}:
                if depth_shading:
                    # Per-point alpha based on depth
                    point_alphas = _compute_depth_alphas(
                        x_traj,
                        y_traj,
                        z_traj,
                        current_elev,
                        current_azim,
                        depth_alpha_front,
                        depth_alpha_back,
                    )
                    # Scatter with individual alphas via RGBA colors
                    base_rgba = np.array(mcolors.to_rgba(c))
                    for pt_idx in range(len(x_traj)):
                        pt_alpha = float(point_alphas[pt_idx]) * float(point_alpha)
                        ax3d.plot(
                            [x_traj[pt_idx]],
                            [y_traj[pt_idx]],
                            [z_traj[pt_idx]],
                            linestyle="None",
                            marker=".",
                            markersize=float(point_size),
                            color=c,
                            alpha=pt_alpha,
                        )
                else:
                    ax3d.plot(
                        x_traj,
                        y_traj,
                        z_traj,
                        linestyle="None",
                        marker=".",
                        markersize=float(point_size),
                        color=c,
                        alpha=float(point_alpha),
                    )

        if plot_initial and initial_phi is not None and initial_theta is not None:
            init_phi_sel = np.asarray(initial_phi).ravel()[sel_idx]
            init_theta_sel = np.asarray(initial_theta).ravel()[sel_idx]
            xi = np.sin(init_theta_sel) * np.cos(init_phi_sel)
            yi = np.sin(init_theta_sel) * np.sin(init_phi_sel)
            zi = np.cos(init_theta_sel)
            for t_idx in range(n_sel):
                ax3d.scatter(
                    [float(xi[t_idx])],
                    [float(yi[t_idx])],
                    [float(zi[t_idx])],
                    s=18,
                    color=colors[t_idx],
                    alpha=0.95,
                    depthshade=False,
                )

        ax3d.set_xlim(-1.05, 1.05)
        ax3d.set_ylim(-1.05, 1.05)
        ax3d.set_zlim(-1.05, 1.05)
        try:
            ax3d.set_box_aspect((1.0, 1.0, 1.0))
        except Exception:
            pass

        # Remove the internal "rectangle" / panes and axis decorations.
        try:
            ax3d.set_axis_off()
        except Exception:
            pass

        ax3d.set_xticks([])
        ax3d.set_yticks([])
        ax3d.set_zticks([])
        ax3d.grid(False)

        try:
            ax3d.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
            ax3d.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
            ax3d.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        except Exception:
            pass

        elev, az = views[idx_ax]
        ax3d.view_init(elev=float(elev), azim=float(az))

    fig.suptitle(
        f"Classical Phase Space of QKT (sphere)\n"
        f"$p$ = {p}, $\\kappa$ = {k}, $\\alpha$ = {alpha:.3f}",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return fig


def evolve_classical_point(
    x: float, y: float, z: float, alpha: float, k: float
) -> Tuple[float, float, float]:
    """Evolve a single point under the classical QKT map.

    The map consists of a rotation around the y-axis by ``alpha``
    followed by a nonlinear kick around the z-axis with angle
    ``k * z_rot**CLASSICAL_Z_EXPONENT``.

    Args:
        x, y, z: Cartesian coordinates on the sphere
        alpha: Rotation angle
        k: Kicking strength

    Returns:
        Tuple of evolved (x, y, z) coordinates
    """
    # Step 1: Rotation around y-axis by angle alpha
    x_rot = x * np.cos(alpha) + z * np.sin(alpha)
    y_rot = y
    z_rot = z * np.cos(alpha) - x * np.sin(alpha)

    # Step 2: Kick around z-axis with fixed z-exponent
    kick_angle = k * (z_rot**CLASSICAL_Z_EXPONENT)
    x_new = x_rot * np.cos(kick_angle) - y_rot * np.sin(kick_angle)
    y_new = y_rot * np.cos(kick_angle) + x_rot * np.sin(kick_angle)
    z_new = z_rot

    return x_new, y_new, z_new


def cartesian_to_spherical(x: float, y: float, z: float) -> Tuple[float, float]:
    """Convert Cartesian coordinates to spherical (theta, phi).

    Args:
        x, y, z: Cartesian coordinates

    Returns:
        Tuple of (theta, phi) in spherical coordinates
    """
    theta = np.arccos(np.clip(z, -1.0, 1.0))

    # Handle phi calculation with proper quadrant determination
    if np.abs(x) < 1e-10 and np.abs(y) < 1e-10:
        phi = 0.0
    else:
        phi = np.arctan2(y, x)

    return theta, phi


def spherical_to_cartesian(theta: float, phi: float) -> Tuple[float, float, float]:
    """Convert spherical coordinates to Cartesian.

    Args:
        theta: Polar angle [0, pi]
        phi: Azimuthal angle [-pi, pi]

    Returns:
        Tuple of (x, y, z) Cartesian coordinates
    """
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    return x, y, z


def run_classical_phase_space(cfg: RunConfig, ctx: RunContext) -> None:
    """Generate classical phase space plot for the QKT system.

    For each initial condition (theta, phi) in a grid:
    1. Convert to Cartesian coordinates (x, y, z)
    2. Evolve under classical QKT map for n_iterations
    3. Convert evolved points back to spherical coordinates
    4. Plot all trajectories on (phi, theta) phase space

    The plot shows the classical phase space structure with fixed points,
    periodic orbits, and chaotic regions.

    Parameters from cfg.params:
      p: QKT parameter p - rotation angle = p * π (default 0.5)
      k: Kicking strength (default 2.5)


       (The classical kick uses a fixed z-exponent CLASSICAL_Z_EXPONENT.)
       n_iterations: Number of map iterations per initial condition (default 400)

      grid_size: Number of initial conditions in each direction (default 17)
      plot_initial: Whether to plot initial points (default True)
      marker_size: Size of points in plot (default 0.5)
      marker_alpha: Transparency of points (default 0.6)

      plot_geometry: "plane" (default) or "sphere" (3D unit sphere)
      sphere_style: "points" (default), "lines", or "both" (sphere only)
      sphere_grid_stride: Plot every Nth initial condition per axis on sphere (default 1)
    """
    # Start timing
    start_time = time.time()

    # Initialize unified output manager
    output = UnifiedOutput("classical_phase_space", Path("results"))

    # Parameters from config
    p = float(
        cfg.params.get("p", 0.5)
    )  # QKT parameter p (consistent with other experiments)
    alpha = p * np.pi  # Rotation angle computed from p
    k = float(cfg.params.get("k", 2.5))
    n_iterations = int(cfg.params.get("n_iterations", 400))
    grid_size = int(cfg.params.get("grid_size", 17))
    plot_initial = bool(cfg.params.get("plot_initial", True))
    marker_size = float(cfg.params.get("marker_size", 0.5))
    marker_alpha = float(cfg.params.get("marker_alpha", 0.6))

    plot_geometry = _normalize_plot_geometry(cfg.params.get("plot_geometry", "plane"))

    # Sphere-only render controls (plane plot ignores these)
    sphere_style = str(cfg.params.get("sphere_style", "points"))
    sphere_grid_stride = int(cfg.params.get("sphere_grid_stride", 1))
    sphere_cmap = str(cfg.params.get("sphere_cmap", "hsv"))
    sphere_point_size = float(
        cfg.params.get("sphere_point_size", max(1.0, marker_size))
    )
    sphere_point_alpha = float(cfg.params.get("sphere_point_alpha", marker_alpha))
    sphere_line_width = float(cfg.params.get("sphere_line_width", 0.5))
    sphere_line_alpha = float(cfg.params.get("sphere_line_alpha", 0.55))
    sphere_wireframe = bool(cfg.params.get("sphere_wireframe", True))
    sphere_wireframe_alpha = float(cfg.params.get("sphere_wireframe_alpha", 0.18))
    sphere_wireframe_n_longitude = int(
        cfg.params.get("sphere_wireframe_n_longitude", 24)
    )
    sphere_wireframe_n_latitude = int(cfg.params.get("sphere_wireframe_n_latitude", 12))

    # Solid sphere surface options
    sphere_surface = bool(cfg.params.get("sphere_surface", True))
    sphere_surface_color = str(cfg.params.get("sphere_surface_color", "0.93"))
    sphere_surface_alpha = float(cfg.params.get("sphere_surface_alpha", 1.0))
    sphere_surface_shade = bool(cfg.params.get("sphere_surface_shade", True))
    sphere_surface_n_longitude = int(cfg.params.get("sphere_surface_n_longitude", 80))
    sphere_surface_n_latitude = int(cfg.params.get("sphere_surface_n_latitude", 40))

    # Lift trajectories slightly off the surface so they remain visible on an opaque sphere.
    sphere_traj_radius_offset = float(cfg.params.get("sphere_traj_radius_offset", 0.01))
    sphere_view_elev = float(cfg.params.get("sphere_view_elev", 20.0))
    sphere_view_azim = float(cfg.params.get("sphere_view_azim", 45.0))
    sphere_view_layout = str(cfg.params.get("sphere_view_layout", "dual"))
    sphere_ortho = bool(cfg.params.get("sphere_ortho", True))

    # Visualization options for improved trajectory visibility
    sphere_silhouette = bool(cfg.params.get("sphere_silhouette", False))
    sphere_silhouette_color = str(cfg.params.get("sphere_silhouette_color", "0.3"))
    sphere_silhouette_alpha = float(cfg.params.get("sphere_silhouette_alpha", 0.6))
    sphere_silhouette_linewidth = float(
        cfg.params.get("sphere_silhouette_linewidth", 1.5)
    )

    # Depth-based shading: fade back-side trajectories for better 3D perception
    sphere_depth_shading = bool(cfg.params.get("sphere_depth_shading", False))
    sphere_depth_alpha_front = float(cfg.params.get("sphere_depth_alpha_front", 1.0))
    sphere_depth_alpha_back = float(cfg.params.get("sphere_depth_alpha_back", 0.1))

    # Hemisphere filter: only show trajectories in specified hemisphere
    # Options: "all", "front", "back", "upper", "lower"
    sphere_hemisphere_filter = str(cfg.params.get("sphere_hemisphere_filter", "all"))

    # Axis indicator options
    sphere_axis_indicator = bool(cfg.params.get("sphere_axis_indicator", True))
    sphere_axis_indicator_position = str(
        cfg.params.get("sphere_axis_indicator_position", "lower_left")
    )
    sphere_axis_indicator_length = float(
        cfg.params.get("sphere_axis_indicator_length", 0.35)
    )

    # Create initial condition grid
    theta_grid = np.linspace(0, np.pi, grid_size)
    phi_grid = np.linspace(-np.pi, np.pi, grid_size)

    n_traj = int(grid_size * grid_size)
    n_steps = int(n_iterations + 1)

    # Store as trajectories so sphere plots can keep orbits visually distinct.
    phi_traj = np.zeros((n_traj, n_steps), dtype=float)
    theta_traj = np.zeros((n_traj, n_steps), dtype=float)

    # Store initial points (always tracked; optionally plotted/saved).
    initial_phi = np.zeros((n_traj,), dtype=float)
    initial_theta = np.zeros((n_traj,), dtype=float)

    # Predefine for type checkers; overwritten after evolution.
    all_phi_points = np.empty((0,), dtype=float)
    all_theta_points = np.empty((0,), dtype=float)

    print(f"Evolving {grid_size}x{grid_size} = {grid_size**2} initial conditions")
    print(f"Parameters: p={p}, alpha={alpha:.4f}, k={k}, iterations={n_iterations}")

    # Evolve each initial condition
    for i, theta_0 in enumerate(theta_grid):
        for j, phi_0 in enumerate(phi_grid):
            idx = i * grid_size + j

            # Store initial point
            initial_theta[idx] = theta_0
            initial_phi[idx] = phi_0

            # Convert initial condition to Cartesian
            x, y, z = spherical_to_cartesian(theta_0, phi_0)

            # Store initial point
            theta_traj[idx, 0] = theta_0
            phi_traj[idx, 0] = phi_0

            # Evolve for n_iterations
            for n in range(n_iterations):
                # Apply classical map with fixed z exponent
                x, y, z = evolve_classical_point(x, y, z, alpha, k)

                # Convert back to spherical
                theta, phi = cartesian_to_spherical(x, y, z)

                # Store evolved point
                theta_traj[idx, n + 1] = theta
                phi_traj[idx, n + 1] = phi

    # Flattened views for plane plotting and saving
    all_phi_points = phi_traj.reshape(-1)
    all_theta_points = theta_traj.reshape(-1)

    # Save data
    data_dict = {
        "phi_points": all_phi_points,
        "theta_points": all_theta_points,
        "phi_traj": phi_traj,
        "theta_traj": theta_traj,
        "p": p,
        "alpha": alpha,
        "k": k,
        "n_iterations": n_iterations,
        "grid_size": grid_size,
        "classical_z_exponent": CLASSICAL_Z_EXPONENT,
        "plot_geometry": plot_geometry,
        "sphere_style": sphere_style,
        "sphere_grid_stride": sphere_grid_stride,
        "sphere_cmap": sphere_cmap,
        "sphere_point_size": sphere_point_size,
        "sphere_point_alpha": sphere_point_alpha,
        "sphere_line_width": sphere_line_width,
        "sphere_line_alpha": sphere_line_alpha,
        "sphere_wireframe": sphere_wireframe,
        "sphere_wireframe_alpha": sphere_wireframe_alpha,
        "sphere_wireframe_n_longitude": sphere_wireframe_n_longitude,
        "sphere_wireframe_n_latitude": sphere_wireframe_n_latitude,
        "sphere_surface": sphere_surface,
        "sphere_surface_color": sphere_surface_color,
        "sphere_surface_alpha": sphere_surface_alpha,
        "sphere_surface_shade": sphere_surface_shade,
        "sphere_surface_n_longitude": sphere_surface_n_longitude,
        "sphere_surface_n_latitude": sphere_surface_n_latitude,
        "sphere_traj_radius_offset": sphere_traj_radius_offset,
        "sphere_view_elev": sphere_view_elev,
        "sphere_view_azim": sphere_view_azim,
        "sphere_view_layout": sphere_view_layout,
        "sphere_ortho": sphere_ortho,
        # Silhouette and depth shading
        "sphere_silhouette": sphere_silhouette,
        "sphere_silhouette_color": sphere_silhouette_color,
        "sphere_silhouette_alpha": sphere_silhouette_alpha,
        "sphere_silhouette_linewidth": sphere_silhouette_linewidth,
        "sphere_depth_shading": sphere_depth_shading,
        "sphere_depth_alpha_front": sphere_depth_alpha_front,
        "sphere_depth_alpha_back": sphere_depth_alpha_back,
        "sphere_hemisphere_filter": sphere_hemisphere_filter,
        # Axis indicator options
        "sphere_axis_indicator": sphere_axis_indicator,
        "sphere_axis_indicator_position": sphere_axis_indicator_position,
        "sphere_axis_indicator_length": sphere_axis_indicator_length,
    }

    if plot_initial:
        data_dict["initial_phi"] = np.asarray(initial_phi)
        data_dict["initial_theta"] = np.asarray(initial_theta)

    data_path = output.save_data(**data_dict)

    # Create plot (plane or sphere)
    init_phi_arr = np.asarray(initial_phi) if plot_initial else None
    init_theta_arr = np.asarray(initial_theta) if plot_initial else None

    if plot_geometry == "plane":
        fig = _plot_phase_space_plane(
            phi_points=all_phi_points,
            theta_points=all_theta_points,
            initial_phi=init_phi_arr,
            initial_theta=init_theta_arr,
            plot_initial=plot_initial,
            marker_size=marker_size,
            marker_alpha=marker_alpha,
            p=p,
            alpha=alpha,
            k=k,
        )
        plot_suffix = "_plane"
    else:
        fig = _plot_phase_space_sphere(
            phi_traj=phi_traj,
            theta_traj=theta_traj,
            grid_size=grid_size,
            initial_phi=init_phi_arr,
            initial_theta=init_theta_arr,
            plot_initial=plot_initial,
            p=p,
            alpha=alpha,
            k=k,
            sphere_style=sphere_style,
            sphere_grid_stride=sphere_grid_stride,
            sphere_cmap=sphere_cmap,
            point_size=sphere_point_size,
            point_alpha=sphere_point_alpha,
            line_width=sphere_line_width,
            line_alpha=sphere_line_alpha,
            wireframe=sphere_wireframe,
            wireframe_alpha=sphere_wireframe_alpha,
            wireframe_n_longitude=sphere_wireframe_n_longitude,
            wireframe_n_latitude=sphere_wireframe_n_latitude,
            surface=sphere_surface,
            surface_color=sphere_surface_color,
            surface_alpha=sphere_surface_alpha,
            surface_shade=sphere_surface_shade,
            surface_n_longitude=sphere_surface_n_longitude,
            surface_n_latitude=sphere_surface_n_latitude,
            traj_radius_offset=sphere_traj_radius_offset,
            view_elev=sphere_view_elev,
            view_azim=sphere_view_azim,
            view_layout=sphere_view_layout,
            ortho=sphere_ortho,
            # Silhouette and depth shading
            silhouette=sphere_silhouette,
            silhouette_color=sphere_silhouette_color,
            silhouette_alpha=sphere_silhouette_alpha,
            silhouette_linewidth=sphere_silhouette_linewidth,
            depth_shading=sphere_depth_shading,
            depth_alpha_front=sphere_depth_alpha_front,
            depth_alpha_back=sphere_depth_alpha_back,
            hemisphere_filter=sphere_hemisphere_filter,
            # Axis indicator options
            axis_indicator=sphere_axis_indicator,
            axis_indicator_position=sphere_axis_indicator_position,
            axis_indicator_length=sphere_axis_indicator_length,
        )
        plot_suffix = "_sphere"

    plot_path = output.save_plot(fig, suffix=plot_suffix)

    # Calculate runtime
    runtime = time.time() - start_time

    # Statistics
    n_total_points = len(all_phi_points)

    # Prepare results
    results = {
        "total_points_plotted": n_total_points,
        "initial_conditions": f"{grid_size} x {grid_size} = {grid_size**2}",
        "iterations_per_point": n_iterations,
        "parameter_p": p,
        "parameter_alpha": f"{alpha:.4f} ({alpha / np.pi:.3f}π)",
        "parameter_k": k,
    }

    # Write to log
    output.append_to_log(
        title=f"Classical Phase Space ({plot_geometry}, p={p}, k={k}, alpha={alpha:.3f})",
        parameters={
            "p": p,
            "alpha": alpha,
            "k": k,
            "n_iterations": n_iterations,
            "grid_size": grid_size,
            "plot_initial": plot_initial,
            "marker_size": marker_size,
            "marker_alpha": marker_alpha,
            "plot_geometry": plot_geometry,
            "sphere_style": sphere_style,
            "sphere_grid_stride": sphere_grid_stride,
            "sphere_cmap": sphere_cmap,
            "sphere_point_size": sphere_point_size,
            "sphere_point_alpha": sphere_point_alpha,
            "sphere_line_width": sphere_line_width,
            "sphere_line_alpha": sphere_line_alpha,
            "sphere_wireframe": sphere_wireframe,
            "sphere_wireframe_alpha": sphere_wireframe_alpha,
            "sphere_wireframe_n_longitude": sphere_wireframe_n_longitude,
            "sphere_wireframe_n_latitude": sphere_wireframe_n_latitude,
            "sphere_surface": sphere_surface,
            "sphere_surface_color": sphere_surface_color,
            "sphere_surface_alpha": sphere_surface_alpha,
            "sphere_surface_shade": sphere_surface_shade,
            "sphere_surface_n_longitude": sphere_surface_n_longitude,
            "sphere_surface_n_latitude": sphere_surface_n_latitude,
            "sphere_traj_radius_offset": sphere_traj_radius_offset,
            "sphere_view_elev": sphere_view_elev,
            "sphere_view_azim": sphere_view_azim,
            "sphere_view_layout": sphere_view_layout,
            "sphere_ortho": sphere_ortho,
            # Silhouette and depth shading
            "sphere_silhouette": sphere_silhouette,
            "sphere_silhouette_color": sphere_silhouette_color,
            "sphere_silhouette_alpha": sphere_silhouette_alpha,
            "sphere_silhouette_linewidth": sphere_silhouette_linewidth,
            "sphere_depth_shading": sphere_depth_shading,
            "sphere_depth_alpha_front": sphere_depth_alpha_front,
            "sphere_depth_alpha_back": sphere_depth_alpha_back,
            "sphere_hemisphere_filter": sphere_hemisphere_filter,
            "seed": cfg.seed,
        },
        results=results,
        plot_path=plot_path,
        data_path=data_path,
        runtime=runtime,
    )

    # Print summary
    print(f"\nPhase space plot completed:")
    print(f"  Total points plotted: {n_total_points:,}")
    print(f"  Runtime: {runtime:.2f} seconds")
    print(f"  Plot saved to: {plot_path}")
    print(f"  Data saved to: {data_path}")
