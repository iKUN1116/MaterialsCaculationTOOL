"""
Volterra displacement field for dislocations in isotropic elastic media.

Supports edge (including edge_add/edge_rm), screw, and mixed dislocations. The displacement field is
based on linear elasticity theory and includes core regularization to
avoid the singularity at the dislocation line.

References
----------
- J.P. Hirth & J. Lothe, *Theory of Dislocations*, 2nd ed., Wiley (1982)
- D. Hull & D.J. Bacon, *Introduction to Dislocations*, 5th ed. (2011)
"""

import logging
import numpy as np
from pymatgen.core import Structure

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Low-level: displacement fields in the local dislocation frame
# ---------------------------------------------------------------------------

def _edge_displacement_local(
    x: np.ndarray,
    y: np.ndarray,
    b_mag: float,
    nu: float,
    core_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Edge dislocation displacement in the local frame.

    Local frame convention:
      x -- slip direction (parallel to edge component of Burgers vector)
      y -- slip plane normal
      z -- dislocation line

    Parameters
    ----------
    x, y : (N,) arrays
        Coordinates relative to the core, in the local frame.
    b_mag : float
        Magnitude of the edge component of the Burgers vector.
    nu : float
        Poisson ratio.
    core_radius : float
        Cutoff distance from the core (Å). Inside this radius the
        displacement is ramped linearly to zero.

    Returns
    -------
    (u_x, u_y) : tuple of (N,) arrays
        Displacement components in the local frame.
    """
    r2 = x ** 2 + y ** 2
    r = np.sqrt(r2)
    # Clip r2 away from zero so that log and 1/r2 stay finite.
    # For atoms exactly aligned with the core along the line direction
    # (r == 0) the elastic solution breaks down entirely -- those atoms
    # get zero displacement through the ramp below.
    eps = 1e-30
    r2_safe = np.maximum(r2, 1e-30)

    # --- Volterra solution (isotropic) ---
    # atomsk uses DATAN(y/x) (range ±π/2) — the elastic field MUST NOT
    # provide Burgers-circuit closure on its own; closure comes entirely
    # from the rigid-body shifts on the x>0 side.  Using arctan2 (range
    # ±π) would place a conflicting branch cut at x<0.
    with np.errstate(divide='ignore', invalid='ignore'):
        theta = np.arctan(y / x)
        theta = np.nan_to_num(theta, nan=0.0)
    denom = 2.0 * (1.0 - nu) * r2_safe

    u_x = b_mag / (2.0 * np.pi) * (
        theta + x * y / denom
    )

    u_y = -b_mag / (2.0 * np.pi) * (
        (1.0 - 2.0 * nu) / (4.0 * (1.0 - nu)) * np.log(r2_safe / (b_mag ** 2 + eps))
        + (x ** 2 - y ** 2) / (4.0 * (1.0 - nu) * r2_safe)
    )

    # --- Core regularization: linear ramp for r < core_radius ---
    if core_radius is not None and core_radius > 0:
        ramp = np.where(r < core_radius, r / core_radius, 1.0)
        u_x *= ramp
        u_y *= ramp

    return u_x, u_y


def _screw_displacement_local(
    x: np.ndarray,
    y: np.ndarray,
    b_mag: float,
    core_radius: float,
) -> np.ndarray:
    """
    Screw dislocation displacement in the local frame.

    Local frame:
      z -- dislocation line (displacement is purely along z).

    Parameters
    ----------
    x, y : (N,) arrays
        Coordinates relative to the core, in the local frame.
    b_mag : float
        Magnitude of the screw component of the Burgers vector.
    core_radius : float
        Cutoff distance.

    Returns
    -------
    u_z : (N,) array
    """
    r2 = x ** 2 + y ** 2
    r = np.sqrt(r2)

    u_z = b_mag / (2.0 * np.pi) * np.arctan2(y, x)

    if core_radius is not None and core_radius > 0:
        ramp = np.where(r < core_radius, r / core_radius, 1.0)
        u_z *= ramp

    return u_z


# ---------------------------------------------------------------------------
# Local-frame construction
# ---------------------------------------------------------------------------

def _build_local_frame(
    dislocation_line: np.ndarray,
    slip_plane_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an orthonormal local frame for the dislocation.

    Returns (e_x, e_y, e_z) where:
      e_z -- unit vector along the dislocation line
      e_y -- unit vector normal to the slip plane
      e_x -- slip direction (positive Cartesian axis, atomsk convention)

    The edge component of the Burgers vector is projected onto e_x;
    the screw component onto e_z.

    Important: e_x is the **remaining positive Cartesian axis**
    (atomsk convention), NOT n×ξ which gives wrong sign for 4/6 axis
    combinations.
    """
    e_z = dislocation_line / np.linalg.norm(dislocation_line)
    e_y = slip_plane_normal / np.linalg.norm(slip_plane_normal)
    # atomsk: a1 = remaining positive Cartesian axis index
    line_idx = int(np.argmax(np.abs(e_z)))
    normal_idx = int(np.argmax(np.abs(e_y)))
    e_x_idx = 3 - line_idx - normal_idx          # remaining index (0+1+2=3)
    e_x = np.eye(3)[e_x_idx]                      # always positive Cartesian dir
    return e_x, e_y, e_z


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def dislocation_displacement(
    cart_coords: np.ndarray,
    burgers_vector: np.ndarray,
    dislocation_line: np.ndarray,
    slip_plane_normal: np.ndarray = None,
    core_position: np.ndarray = None,
    dislocation_type: str = "mixed",
    poisson: float = 0.33,
    core_radius: float = None,
) -> np.ndarray:
    """
    Compute the Volterra displacement field for a straight dislocation.

    Parameters
    ----------
    cart_coords : (N, 3) np.ndarray
        Cartesian coordinates of atoms (Å).
    burgers_vector : (3,) array-like
        Burgers vector in Cartesian coordinates (Å).
    dislocation_line : (3,) array-like
        Dislocation line direction in Cartesian coordinates. Will be
        normalized internally.
    slip_plane_normal : (3,) array-like, optional
        Normal to the slip plane in Cartesian coordinates. Required for
        edge and mixed dislocations; ignored for pure screw.
    core_position : (3,) array-like, optional
        Position of the dislocation core in Cartesian coordinates (Å).
        Defaults to the origin.
    dislocation_type : str
        One of ``"edge"``, ``"edge_add"``, ``"edge_rm"``, ``"screw"``,
        ``"mixed"``. For ``"mixed"``, the Burgers vector is automatically
        decomposed into edge and screw components relative to the line
        direction.
    poisson : float
        Poisson ratio (only used for edge component).
    core_radius : float, optional
        Distance from the core (Å) inside which the displacement is
        ramped linearly to zero. If ``None`` (default), automatically
        estimated as half the nearest-neighbour distance from
        *cart_coords*.

    Returns
    -------
    displacements : (N, 3) np.ndarray
        Displacement vectors in Cartesian coordinates (Å).
    """
    b = np.asarray(burgers_vector, dtype=float)
    xi = np.asarray(dislocation_line, dtype=float)
    xi = xi / np.linalg.norm(xi)

    if core_position is None:
        core = np.zeros(3)
    else:
        core = np.asarray(core_position, dtype=float)

    if dislocation_type not in ("edge", "edge_add", "edge_rm", "screw", "mixed"):
        raise ValueError(
            f"dislocation_type must be 'edge', 'edge_add', 'edge_rm', "
            f"'screw', or 'mixed'; got '{dislocation_type}'"
        )

    # --- auto core_radius from nearest-neighbour distance if not given ---
    if core_radius is None:
        rng = np.random.default_rng()
        n_sample = min(200, len(cart_coords))
        idx_sample = rng.choice(len(cart_coords), size=n_sample, replace=False)
        sample = cart_coords[idx_sample]
        diffs = sample[:, None, :] - sample[None, :, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=-1))
        nn_per_atom = np.array([np.min(row[row > 1e-6]) for row in dists])
        nn_dist = float(np.mean(nn_per_atom))
        core_radius = nn_dist / 2.0
        logger.info("Core radius auto-set to %.3f Å.", core_radius)

    # --- Decompose Burgers vector ---
    b_screw = np.dot(b, xi) * xi
    b_edge = b - b_screw

    # --- Build local frame ---
    n = np.asarray(slip_plane_normal, dtype=float) if slip_plane_normal is not None else None
    e_x, e_y, e_z = _build_local_frame(xi, n)

    # --- Project Burgers vector onto local frame ---
    b_edge_on_x = np.dot(b_edge, e_x)
    b_screw_on_z = np.dot(b_screw, e_z)
    b_edge_mag = abs(b_edge_on_x)
    b_screw_mag = abs(b_screw_on_z)

    if dislocation_type in ("edge", "edge_add", "edge_rm") and b_edge_mag < 1e-12:
        raise ValueError(
            "Edge dislocation requested but Burgers vector has no edge component "
            "in the slip plane (b is parallel to the dislocation line or "
            "perpendicular to the slip direction)."
        )
    if dislocation_type == "screw" and b_screw_mag < 1e-12:
        raise ValueError(
            "Screw dislocation requested but Burgers vector has no screw component "
            "(b is perpendicular to the dislocation line)."
        )

    # --- Relative coordinates in local frame ---
    r_vec = cart_coords - core  # (N, 3)
    x_local = np.dot(r_vec, e_x)
    y_local = np.dot(r_vec, e_y)

    # --- Compute displacement in local frame ---
    disp = np.zeros_like(cart_coords)

    if dislocation_type in ("edge", "edge_add", "edge_rm", "mixed") and b_edge_mag > 1e-12:
        u_x, u_y = _edge_displacement_local(
            x_local, y_local, b_edge_on_x, poisson, core_radius
        )
        disp += np.outer(u_x, e_x) + np.outer(u_y, e_y)

    if dislocation_type in ("screw", "mixed") and b_screw_mag > 1e-12:
        u_z = _screw_displacement_local(
            x_local, y_local, b_screw_on_z, core_radius
        )
        disp += np.outer(u_z, e_z)

    return disp


def apply_dislocation(
    structure: Structure,
    burgers_vector: np.ndarray,
    dislocation_line: np.ndarray,
    slip_plane_normal: np.ndarray = None,
    core_position: np.ndarray = None,
    dislocation_type: str = "mixed",
    poisson: float = 0.33,
) -> Structure:
    """
    Apply a dislocation displacement field to a structure.

    Parameters
    ----------
    structure : pymatgen.Structure
        Input perfect-crystal structure.
    burgers_vector, dislocation_line, slip_plane_normal,
    core_position, dislocation_type, poisson :
        See :func:`dislocation_displacement`.

    Returns
    -------
    pymatgen.Structure
        A new structure with the dislocation displacement applied.
    """
    stru = structure.copy()
    coords = stru.cart_coords

    disp = dislocation_displacement(
        cart_coords=coords,
        burgers_vector=burgers_vector,
        dislocation_line=dislocation_line,
        slip_plane_normal=slip_plane_normal,
        core_position=core_position,
        dislocation_type=dislocation_type,
        poisson=poisson,
        core_radius=None,  # auto-detected inside dislocation_displacement
    )

    # Apply displacement to Cartesian coordinates
    new_coords = coords + disp
    for i, site in enumerate(stru):
        site.coords = new_coords[i]

    logger.info(
        "Applied %s dislocation: |b|=%.3f Å",
        dislocation_type,
        np.linalg.norm(burgers_vector),
    )
    logger.info(
        "  max displacement=%.3f Å",
        np.max(np.linalg.norm(disp, axis=1)),
    )

    return stru
