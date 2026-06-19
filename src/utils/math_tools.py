# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Mathematical and geometric utilities for vector operations,
lattice manipulations, and rigid structure rotations.
"""

import numpy as np
from math import gcd
from functools import reduce
from pymatgen.core.operations import SymmOp
from pymatgen.core import Structure, Lattice

# ---------------------------------------------------------------------------
# Vector operations
# ---------------------------------------------------------------------------


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    """
    Compute the L2 norm of a vector and return the unit vector.

    Parameters
    ----------
    vector : np.ndarray
        Input vector.

    Returns
    -------
    np.ndarray
        Normalized vector. If the norm is zero the original vector
        is returned to avoid division-by-zero.
    """
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def parse_direction(direction_str: str) -> int:
    """
    Convert a direction label to an axis index.

    Parameters
    ----------
    direction_str : str
        One of ``x``, ``y``, ``z`` (case-insensitive).

    Returns
    -------
    int
        0, 1, or 2 corresponding to x, y, z.
    """
    axis_map = {"x": 0, "y": 1, "z": 2}
    return axis_map[direction_str.lower()]


def reduce_vector(vector):
    """
    Reduce an integer vector by its greatest common divisor.

    Parameters
    ----------
    vector : iterable of int

    Returns
    -------
    tuple of int
        Reduced vector.
    """
    d = abs(reduce(gcd, vector))
    return tuple(int(i / d) for i in vector)


# ---------------------------------------------------------------------------
# Structure operations
# ---------------------------------------------------------------------------


def normalize_positions(structure: Structure) -> Structure:
    """
    Wrap all fractional coordinates into the [0, 1) interval.

    Parameters
    ----------
    structure : Structure
        Input pymatgen Structure (modified in place).

    Returns
    -------
    Structure
        The same structure instance with wrapped coordinates.
    """
    for site in structure:
        site.frac_coords = site.frac_coords - np.floor(site.frac_coords)
    return structure


def rotate_align_vector(
    structure: Structure,
    vec_from: np.ndarray,
    vec_to: np.ndarray,
    tol: float = 1e-50,
) -> Structure:
    """
    Rigidly rotate *structure* so that *vec_from* aligns with *vec_to*.

    Both vectors are interpreted in Cartesian coordinates. The rotation
    follows the row-vector convention ``v' = v @ R``.

    Parameters
    ----------
    structure : Structure
        Input structure.
    vec_from : array-like (3,)
        Source Cartesian vector.
    vec_to : array-like (3,)
        Target Cartesian vector.
    tol : float
        Numerical tolerance for treating a norm as zero.

    Returns
    -------
    Structure
        Rotated copy of the input structure.
    """
    v1 = np.asarray(vec_from.copy(), dtype=float)
    v2 = np.asarray(vec_to.copy(), dtype=float)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < tol or n2 < tol:
        raise ValueError("Input vectors must be non-zero")
    v1 /= n1
    v2 /= n2
    cos_t = np.clip(np.dot(v1, v2), -1.0, 1.0)

    if abs(cos_t - 1.0) < tol:
        return structure.copy()

    if abs(cos_t + 1.0) < tol:
        axis = np.cross(v1, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < tol:
            axis = np.cross(v1, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        angle = np.pi
    else:
        axis = np.cross(v1, v2)
        axis /= np.linalg.norm(axis)
        angle = np.arccos(cos_t)

    ux, uy, uz = axis
    c, s = np.cos(angle), np.sin(angle)

    # Rodrigues rotation matrix (row-vector convention)
    R = np.array(
        [
            [c + ux * ux * (1 - c), ux * uy * (1 - c) - uz * s, ux * uz * (1 - c) + uy * s],
            [uy * ux * (1 - c) + uz * s, c + uy * uy * (1 - c), uy * uz * (1 - c) - ux * s],
            [uz * ux * (1 - c) - uy * s, uz * uy * (1 - c) + ux * s, c + uz * uz * (1 - c)],
        ]
    )

    stru_rot = structure.copy()
    stru_rot.apply_operation(SymmOp.from_rotation_and_translation(R))
    return stru_rot
