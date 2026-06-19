# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import numpy as np
import logging
from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/DetectOverlap",
    "input_structure": "POSCAR",
    "tol": "0.5"
}


def minimum_image_batch(displacements, lattice_matrix):
    """
    Apply minimum image convention (vectorized).

    Parameters
    ----------
    displacements : (N,3) ndarray
    lattice_matrix : (3,3) ndarray
    """
    inv_lat = np.linalg.inv(lattice_matrix)
    frac_disp = displacements @ inv_lat
    frac_disp -= np.round(frac_disp)
    return frac_disp @ lattice_matrix


def detect_overlap_pairs(cart_coords, lattice_matrix, tol):
    """
    Find all overlapping atom pairs in a structure.

    Parameters
    ----------
    cart_coords : (N, 3) ndarray
        Cartesian coordinates of all atoms.
    lattice_matrix : (3, 3) ndarray
        Lattice vectors as rows.
    tol : float
        Distance threshold (Å). Pairs with distance < tol are flagged.

    Returns
    -------
    list of (i, j, distance)
        Each entry: (atom_index_i, atom_index_j, distance_in_Å).
        Only pairs with i < j and distance < tol are included.
    """
    n_atoms = len(cart_coords)
    overlaps = []

    for i in range(n_atoms):
        # Vector from atom i to all atoms j > i
        j_indices = np.arange(i + 1, n_atoms)
        diffs = cart_coords[j_indices] - cart_coords[i]

        # Apply minimum image convention
        diffs_mic = minimum_image_batch(diffs, lattice_matrix)
        distances = np.linalg.norm(diffs_mic, axis=1)

        # Find overlaps
        mask = distances < tol
        for j, d in zip(j_indices[mask], distances[mask]):
            overlaps.append((i, j, d))

    return overlaps


def print_overlaps(overlaps, species_list):
    """Log overlapping atom pairs."""
    if not overlaps:
        logger.info("  No overlapping atoms detected.")
        return

    logger.info(output_utils.SEP_MINOR)
    logger.info("  Overlapping Atom Pairs")
    logger.info(output_utils.SEP_MINOR)
    logger.info(f"  {'Pair':>6s}  {'Atom_i':>6s}  {'Atom_j':>6s}  {'Specie_i':>8s}  {'Specie_j':>8s}  {'Distance (Å)':>14s}")
    for idx, (i, j, d) in enumerate(overlaps):
        logger.info(
            f"  {idx + 1:>6d}  {i:>6d}  {j:>6d}  "
            f"{species_list[i]:>8s}  {species_list[j]:>8s}  {d:>14.6f}"
        )


def save_overlaps(overlaps, species_list, filename="overlap_results.dat"):
    """Save overlapping pairs to a file."""
    with open(filename, "w") as f:
        f.write("# Overlapping atom pairs\n")
        f.write(f"# pair_idx  atom_i  atom_j  specie_i  specie_j  distance_Ang\n")
        for idx, (i, j, d) in enumerate(overlaps):
            f.write(
                f"{idx + 1:>6d}  {i:>6d}  {j:>6d}  "
                f"{species_list[i]:>8s}  {species_list[j]:>8s}  {d:>12.6f}\n"
            )
    logger.info(f"  Results saved to: {filename}")


def DetectOverlap(params_dict=None):
    """
    Detect overlapping atoms in a structure.

    Computes all pairwise interatomic distances under minimum image
    convention (PBC-aware).  Atom pairs with distance below *tol*
    (default 0.5 Å) are reported as overlapping.
    """
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("DetectOverlap started")

    try:
        tol = params["tol"]
        logger.info(f"  Input structure : {params['input_structure']}")
        logger.info(f"  Tolerance       : {tol:.4f} Å")

        stru = structure_io.read_single_structure(params["input_structure"])
        stru = math_tools.normalize_positions(stru)

        cart_coords = stru.cart_coords
        lattice_matrix = stru.lattice.matrix
        species = [str(site.specie) for site in stru]

        n_atoms = len(cart_coords)
        logger.info(f"  Number of atoms : {n_atoms}")

        # Compute all pairwise distances and find overlaps
        overlaps = detect_overlap_pairs(cart_coords, lattice_matrix, tol)

        logger.info(f"  Overlap pairs found : {len(overlaps)}")
        print_overlaps(overlaps, species)

        if overlaps:
            save_overlaps(overlaps, species)

        logger.info("DetectOverlap done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("DetectOverlap failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    DetectOverlap(params_dict)


def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure tol", args
    )
    DetectOverlap(params)
