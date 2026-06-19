# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pathlib import Path
import numpy as np 
from typing import Dict, Any, List

from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Default parameters
# -----------------------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/AddSpecifiedAtom",
    "input_structure": "POSCAR",
    "is_frac": "True",
    "element_type": "H",
    "element_pos": "0.5 0.5 0.5",
    "output": "POSCAR_Add"
}

# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def AddSpecifiedAtom(params_dict: Dict[str, Any] = None) -> None:
    """Fix atoms using selective dynamics (by layer or height)."""

    params = composite_tools.format_parameters(
        basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    )

    logger.info(output_utils.SEP)
    logger.info("AddSpecifiedAtom started")

    try:
        stru = structure_io.read_single_structure(params["input_structure"])
        stru = math_tools.normalize_positions(stru)
        is_frac = params["is_frac"]

        if is_frac:
            is_cart = False
        else:
            is_cart = True
        element_type = params["element_type"]
        element_pos = params["element_pos"]
        output = Path(params["output"])

        # Append a site to the structure.
        stru.append(species=element_type, coords=element_pos, coords_are_cartesian=is_cart)
        stru.sort()

        # Output
        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(stru, str(output), True, "vasp", direct=True)

        logger.info(f"Add-specified-atom structure written to: {output}")
        logger.info("AddSpecifiedAtom done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("AddSpecifiedAtom failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# User interface
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    AddSpecifiedAtom(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure element_type element_pos", args
    )
    AddSpecifiedAtom(params)
