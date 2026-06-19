#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

# ----------------------------------------
# Logger
# ----------------------------------------
logger = logging.getLogger(__name__)

# ----------------------------------------
# Default parameters
# ----------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/SwapAxes",
    "input_structure": "POSCAR",
    "swap_axes": "a b",        # "a b", "b c", "a c"
    "output": "POSCAR_Swapped",
}

# ============================================================
# Axis utilities
# ============================================================
def axis_to_index(label: str) -> int:
    label = label.lower()
    if label in ("a", "x", "0"):
        return 0
    if label in ("b", "y", "1"):
        return 1
    if label in ("c", "z", "2"):
        return 2
    raise ValueError(f"Invalid axis label: {label}")


# ============================================================
# Integer transformation matrix for swapping axes
# ============================================================
def swap_matrix(i: int, j: int) -> np.ndarray:
    """
    Return integer transformation matrix for swapping axis i and j.
    """
    P = np.eye(3, dtype=int)
    P[[i, j]] = P[[j, i]]
    return P

# ============================================================
# Main MCT function
# ============================================================
def SwapAxes(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("SwapAxes started")

    try:
        input_file = params["input_structure"]
        axis_pair = params["swap_axes"]
        output = Path(params["output"])

        if len(axis_pair) != 2:
            raise ValueError("swap_axes must contain exactly two axes, e.g. 'a b'")

        i = axis_to_index(axis_pair[0])
        j = axis_to_index(axis_pair[1])

        stru = structure_io.read_single_structure(input_file)
        stru = math_tools.normalize_positions(stru)

        if i != j:
            P = swap_matrix(i, j)
            logger.debug(f"Supercell transform matrix:\n{P}")
            stru.make_supercell(P)
        else:
            logger.info("Identical axes specified, no transformation applied.")

        stru = math_tools.normalize_positions(stru)
        stru = composite_tools.rotate_to_lower_triangular(stru)

        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(stru, str(output), True, "vasp", direct=True)

        logger.info(f"Swapped structure written to: {output}")
        logger.info("SwapAxes done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("SwapAxes failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# -----------------------------------------------------
# User interfaces
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    SwapAxes(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure swap_axes", args
    )
    SwapAxes(params)
