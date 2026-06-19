# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, List

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Default parameters
# -----------------------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/MoveAtoms",
    "input_structure": "POSCAR",
    "select_by_layer": "True",           # True: target_region = layer indices / False: target_region = height range
    "target_region": "0",                # layer indices e.g. "1 -1" | height range e.g. "0.3 0.5"
    "tolerance": "0.001",                # tolerance for layer identification
    "displacement": "0 0 0.2",           # displacement in fractional coords (dx dy dz)
    "output": "POSCAR_move"
}


def check_within_tolerance(target: float, refs: List[float], tol: float) -> bool:
    return any(abs(target - v) <= tol for v in refs)


# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def MoveAtoms(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("MoveAtoms started")

    try:
        # Load structure
        structure = structure_io.read_single_structure(params["input_structure"])

        axis = 2  # z-direction only
        tol = params["tolerance"]

        # Identify target atoms
        if params["select_by_layer"]:
            target_layers = composite_tools.identify_atom_layers(
                structure, axis, tol, params["target_region"]
            )
            target_indices = [
                i for i, site in enumerate(structure)
                if check_within_tolerance(site.frac_coords[axis], target_layers, tol)
            ]
        else:
            low, high = params["target_region"]
            target_indices = [
                i for i, site in enumerate(structure)
                if low <= site.frac_coords[axis] <= high
            ]

        # Apply displacement in fractional coordinates
        displacement = np.array(params["displacement"])

        for idx in target_indices:
            new_coords = structure[idx].frac_coords + displacement
            structure[idx].frac_coords = new_coords % 1.0

        # Save
        basic_tools.ensure_directory(params["output"])
        structure_io.write_structures(structure, params["output"], True, "vasp", direct=True)

        logger.info("Moved %d atoms, saved to '%s'", len(target_indices), params["output"])
        logger.info("MoveAtoms done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("MoveAtoms failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    MoveAtoms(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure displacement", args
    )
    MoveAtoms(params)
