# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import numpy as np
import logging
from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/AtomDisplacement",
    "input_structure": "POSCAR  CONTCAR"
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
    Calculate atomic displacement between two structures
    """
    if len(struct1) != len(struct2):
        raise ValueError("Number of atoms does not match between structures.")

    lattice = struct1.lattice.matrix

    cart1 = struct1.cart_coords
    cart2 = struct2.cart_coords

    # Vectorized displacement
    disp = cart2 - cart1
    disp = minimum_image_batch(disp, lattice)

    mag = np.linalg.norm(disp, axis=1)

    # Combine results: [fx, fy, fz, dx, dy, dz, |d|]
    results = np.column_stack([
        cart1,
        disp,
        mag
    ])

    return results


# =========================
# Sorting
# =========================
def sort_results(results):
    """
    Sort by displacement magnitude (descending)
    """
    return results[np.argsort(-results[:, -1])]


# =========================
# Output
# =========================
def print_results(results):
    logger.info(output_utils.SEP_MINOR)
    logger.info("Atomic Displacement Analysis (PBC-aware)")
    logger.info(output_utils.SEP_MINOR)
    logger.info("Structure 2 is used as the reference structure.")
    logger.info(
        " fx       fy       fz        dx (Å)   dy (Å)   dz (Å)   |d| (Å)"
    )

    for r in results:
        logger.info(
            f"{r[0]:7.4f}, {r[1]:7.4f}, {r[2]:7.4f},  "
            f"{r[3]:8.4f}, {r[4]:8.4f}, {r[5]:8.4f},  "
            f"{r[6]:8.4f}"
        )


def save_results(results, filename="displacement_sorted.dat"):
    header = "# fx fy fz dx(Å) dy(Å) dz(Å) |d|(Å)"
    np.savetxt(filename, results, header=header, fmt="%.6f")
    logger.info(f"Results saved to: {filename}")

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

        struct1 = structure_io.read_single_structure(poscar_initial)
        struct1 = math_tools.normalize_positions(struct1)
        struct1 = composite_tools.rotate_to_lower_triangular(struct1)
        struct2 = structure_io.read_single_structure(poscar_final)
        struct2 = math_tools.normalize_positions(struct2)
        struct2 = composite_tools.rotate_to_lower_triangular(struct2)

        results = calculate_displacement(struct1, struct2)

        print_results(results)
        save_results(results)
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
