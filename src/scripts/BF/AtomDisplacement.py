# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Compute per-atom displacement between two structures with minimum-image
convention (PBC-aware).  Typical use: compare POSCAR (initial) and
CONTCAR (final) after a VASP relaxation.
"""

import numpy as np
import logging
from pathlib import Path

from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/AtomDisplacement",
    "input_structure": "POSCAR  CONTCAR",
    "output": "displacement_sorted.dat",
}


# =========================
# Core math
# =========================
def minimum_image_batch(displacements, lattice_matrix):
    """
    Apply minimum image convention (vectorized)

    Parameters
    ----------
    displacements : (N,3) ndarray
    lattice_matrix : (3,3) ndarray
    """
    inv_lat = np.linalg.inv(lattice_matrix)

    frac_disp = displacements @ inv_lat
    frac_disp -= np.round(frac_disp)

    return frac_disp @ lattice_matrix


# =========================
# Main calculation
# =========================
def calculate_displacement(struct1, struct2):
    """
    Calculate atomic displacement between two structures.

    Returns (N, 7) ndarray with columns:
        [x0, y0, z0, dx, dy, dz, |d|]
    where (x0,y0,z0) are Cartesian coordinates in struct1,
    (dx,dy,dz) is the minimum-image displacement vector,
    and |d| is its magnitude.
    """
    if len(struct1) != len(struct2):
        raise ValueError("Number of atoms does not match between structures.")

    lattice = struct1.lattice.matrix

    cart1 = struct1.cart_coords
    cart2 = struct2.cart_coords

    # Vectorized displacement with minimum-image convention
    disp = cart2 - cart1
    disp = minimum_image_batch(disp, lattice)

    mag = np.linalg.norm(disp, axis=1)

    # Combine results: [x0, y0, z0, dx, dy, dz, |d|]
    results = np.column_stack([cart1, disp, mag])

    return results


# =========================
# Output
# =========================
def output_results(results, output_file):
    """Write right-aligned fixed-width table to screen and file.

    Format follows the same convention as SearchOrthogonalABPlane:
    right-aligned columns, header widths match data widths, ``# `` prefix
    in the file header line.
    """
    # Sort by displacement magnitude (descending)
    results = results[np.argsort(-results[:, -1])]

    # Column widths — header and data must match
    hdr = (
        f"  {'x0 (Å)':>10s}  {'y0 (Å)':>10s}  {'z0 (Å)':>10s}  "
        f"{'dx (Å)':>10s}  {'dy (Å)':>10s}  {'dz (Å)':>10s}  {'|d| (Å)':>10s}"
    )
    logger.info(hdr)

    with open(output_file, "w") as f:
        f.write("# " + hdr.strip() + "\n")

        for r in results:
            line = (
                f"  {r[0]:>10.4f}  {r[1]:>10.4f}  {r[2]:>10.4f}  "
                f"{r[3]:>10.6f}  {r[4]:>10.6f}  {r[5]:>10.6f}  {r[6]:>10.6f}\n"
            )
            f.write(line)
            logger.info(line.rstrip())

    # Summary
    max_idx = np.argmax(results[:, -1])
    total_disp = np.sum(results[:, -1])
    logger.info(
        f"Max displacement: atom {max_idx + 1}, "
        f"|d| = {results[max_idx, -1]:.6f} Å"
    )
    logger.info(f"Total displacement: {total_disp:.6f} Å")


# =========================
# Main interface
# =========================
def AtomDisplacement(params_dict=None):
    """
    Entry point for MCT
    """
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("AtomDisplacement started")

    try:
        poscar_initial, poscar_final = params["input_structure"]
        output_file = params["output"]

        struct1 = structure_io.read_single_structure(poscar_initial)
        struct1 = math_tools.normalize_positions(struct1)
        struct1 = composite_tools.rotate_to_lower_triangular(struct1)
        struct2 = structure_io.read_single_structure(poscar_final)
        struct2 = math_tools.normalize_positions(struct2)
        struct2 = composite_tools.rotate_to_lower_triangular(struct2)

        results = calculate_displacement(struct1, struct2)
        output_results(results, output_file)

        logger.info("AtomDisplacement done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("AtomDisplacement failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# =========================
# Interactive mode
# =========================
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    AtomDisplacement(params)


def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure", args
    )
    AtomDisplacement(params)
