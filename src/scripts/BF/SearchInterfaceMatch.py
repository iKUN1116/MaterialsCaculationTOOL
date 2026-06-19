# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple
from pymatgen.core import Structure

from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/SearchInterfaceMatch",
    "input_structure": "POSCAR1 POSCAR2",
    "step": "2",
    "cutoff": "50 50",
    "output": "match_results.txt"
}

# ============================================================
# Utility
# ============================================================

def _round_and_fix_singular(mat: np.ndarray) -> np.ndarray:
    """Round matrix and ensure no zero row/column."""

    def round_away(x):
        return 0 if x == 0 else np.sign(x) * np.ceil(abs(x))

    rounded = np.around(mat)

    # fix zero rows
    for i in range(rounded.shape[0]):
        if not rounded[i].any():
            j = np.argmax(np.abs(mat[i]))
            rounded[i, j] = round_away(mat[i, j])

    # fix zero cols
    for j in range(rounded.shape[1]):
        if not rounded[:, j].any():
            i = np.argmax(np.abs(mat[:, j]))
            rounded[i, j] = round_away(mat[i, j])

    return rounded.astype(int)


def generate_size_combinations(max_edge, cutoff_a, cutoff_b, step, fixed_c):
    sizes_a = np.arange(max_edge, cutoff_a, step)
    sizes_b = np.arange(max_edge, cutoff_b, step)

    grid_a, grid_b = np.meshgrid(sizes_a, sizes_b, indexing='ij')

    combos = np.column_stack([
        grid_a.ravel(),
        grid_b.ravel(),
        np.full(grid_a.size, fixed_c)
    ])

    return combos[np.argsort(combos.sum(axis=1))]

def lattice_mismatch_2d(L1, L2):
    def normalize(a, b):
        area = np.linalg.norm(np.cross(a, b))
        return a / np.sqrt(area), b / np.sqrt(area)

    def metric_2d(a, b):
        return np.array([
            [np.dot(a, a), np.dot(a, b)],
            [np.dot(b, a), np.dot(b, b)]
        ])

    a1, b1, _ = L1
    a2, b2, _ = L2

    a1, b1 = normalize(a1, b1)
    a2, b2 = normalize(a2, b2)

    G1 = metric_2d(a1, b1)
    G2 = metric_2d(a2, b2)

    denominator = (np.linalg.norm(G1) + np.linalg.norm(G2)) / 2
    return np.linalg.norm(G1 - G2) / denominator


def load_two_structures(input_str: str) -> Tuple[Structure, Structure]:
    names = input_str

    if len(names) == 1:
        logger.info("Only one structure provided → using it twice.")
        stru = structure_io.read_single_structure(names[0])
        return stru.copy(), stru.copy()

    if len(names) != 2:
        raise ValueError("input_structure must be 'A' or 'A B'")

    return (structure_io.read_single_structure(names[0]),
            structure_io.read_single_structure(names[1]))


# ============================================================
# Core
# ============================================================

def SearchInterfaceMatch(params_dict: Dict[str, Any] = None) -> None:

    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("SearchInterfaceMatch started")

    try:
        # -------- parameters --------
        step = float(params["step"])
        cutoff_a, cutoff_b = params["cutoff"]
        output_file = Path(params["output"])

        # -------- load --------
        stru1, stru2 = load_two_structures(params["input_structure"])

        lat1 = stru1.lattice.matrix
        lat2 = stru2.lattice.matrix

        # -------- search space --------
        max_edge = max(
            stru1.lattice.a, stru1.lattice.b,
            stru2.lattice.a, stru2.lattice.b
        )

        size_combos = generate_size_combinations(
            max_edge, cutoff_a, cutoff_b, step, fixed_c=1
        )

        inv1 = np.linalg.inv(lat1)
        inv2 = np.linalg.inv(lat2)

        mismatch_list = []
        matrices_list = []
        expect_list = []

        # ============================================================
        # main loop
        # ============================================================
        logger.info("a               b               mismatch")

        for size_a, size_b, size_c in size_combos:

            target_lat = np.array([
                [size_a, 0, 0],
                [0, size_b, 0],
                [0, 0, size_c]
            ])

            T1 = _round_and_fix_singular(target_lat @ inv1)
            T2 = _round_and_fix_singular(target_lat @ inv2)

            lat1_new = T1 @ lat1
            lat2_new = T2 @ lat2

            mismatch = lattice_mismatch_2d(lat1_new, lat2_new)

            mismatch_list.append(mismatch)
            matrices_list.append([T1, T2])
            expect_list.append(target_lat)

            logger.info(f"{size_a:<10.2f} {size_b:<10.2f} {mismatch:.6f}")

        # -------- sort --------
        order = np.argsort(mismatch_list)

        mismatch_sorted = [mismatch_list[i] for i in order]
        matrices_sorted = [matrices_list[i] for i in order]
        expect_sorted = [expect_list[i] for i in order]

        # -------- output best --------
        if mismatch_sorted:
            logger.info("Best result:")
            logger.info(f"Mismatch: {mismatch_sorted[0]:.6f}")
            logger.info(f"Target lattice:\n{expect_sorted[0]}")
            logger.info("T1:")
            logger.info(matrices_sorted[0][0])
            logger.info("T2:")
            logger.info(matrices_sorted[0][1])
        else:
            logger.info("No valid match found.")

        # ============================================================
        # write full results
        # ============================================================
        top_n = min(50, len(mismatch_sorted))  # Prevent file from being too large

        with open(output_file, "w") as f:
            f.write("==== Interface Match Results ====\n\n")

            for i in range(top_n):
                f.write(f"--- Rank {i+1} ---\n")
                f.write(f"Mismatch: {mismatch_sorted[i]:.8f}\n")

                f.write("Target lattice:\n")
                f.write(f"{expect_sorted[i]}\n")

                f.write("T1:\n")
                f.write(f"{matrices_sorted[i][0]}\n")

                f.write("T2:\n")
                f.write(f"{matrices_sorted[i][1]}\n")

                f.write("\n")

        logger.info(f"Full results written to: {output_file}")
        logger.info("SearchInterfaceMatch done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("SearchInterfaceMatch failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# ============================================================
# Interface
# ============================================================

def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    SearchInterfaceMatch(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure step cutoff", args
    )
    SearchInterfaceMatch(params)
