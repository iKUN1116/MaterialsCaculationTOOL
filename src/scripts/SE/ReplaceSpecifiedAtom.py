# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pathlib import Path
import numpy as np
from typing import Dict, Any

from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Default parameters
# -----------------------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/ReplaceSpecifiedAtom",
    "input_structure": "POSCAR",
    "is_frac": "True",
    "position": "0.5 0.5 0.5",
    "element_type": "H",
    "output": "POSCAR_replace",
}

# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def ReplaceSpecifiedAtom(params_dict: Dict[str, Any] = None) -> None:
    """Replace the atom nearest to a specified position with a target element."""

    params = composite_tools.format_parameters(
        basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    )

    logger.info(output_utils.SEP)
    logger.info("ReplaceSpecifiedAtom started")

    try:
        stru = structure_io.read_single_structure(params["input_structure"])
        stru = math_tools.normalize_positions(stru)
        element_type = params["element_type"]
        output = Path(params["output"])

        pos = params["position"]
        if params["is_frac"]:
            target = np.dot(pos, stru.lattice.matrix)
        else:
            target = np.array(pos, dtype=float)

        distances = np.linalg.norm(stru.cart_coords - target, axis=1)
        idx = int(np.argmin(distances))

        logger.info(f"Nearest atom: index {idx}, species {stru[idx].species_string}, "
                    f"distance = {distances[idx]:.3f} A")
        logger.info(f"Replacing with: {element_type}")

        stru.replace(idx, species=element_type)
        stru.sort()

        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(stru, str(output), True, "vasp", direct=True)

        logger.info(f"Replaced structure written to: {output}")
        logger.info("ReplaceSpecifiedAtom done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("ReplaceSpecifiedAtom failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# -----------------------------------------------------
# User interface
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    ReplaceSpecifiedAtom(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure position element_type", args
    )
    ReplaceSpecifiedAtom(params)
