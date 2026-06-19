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
    "function": "SE/SuperCell",
    "input_structure": "POSCAR",
    "scaling_matrix": "1 1 1",  # Supports 3-element or 3×3 integer matrix
    "output": "POSCAR_Supercell"
}

# -----------------------------------------------------
# Main function: SuperCell
# -----------------------------------------------------
def SuperCell(params_dict: Dict[str, Any] = None) -> None:
    """
    Generate a supercell structure using either a 3-element scale vector or a 3×3 integer matrix.
    Examples:
        scaling_matrix = "2 2 2"                → uniform scaling
        scaling_matrix = "2 0 0  0 2 0  0 0 2" → explicit 3×3 transformation
    """
    # ===== Parameter loading =====
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("SuperCell started")

    try:
        input_path = Path(params["input_structure"])
        output_path = Path(params["output"])

        stru = structure_io.read_single_structure(input_path)

        # ===== Normalize atomic positions =====
        stru = math_tools.normalize_positions(stru)

        # ===== Parse scaling_matrix =====
        scaling = np.array(params["scaling_matrix"], dtype=int)
        if scaling.size == 3:
            scaling_matrix = np.diag(scaling)
        elif scaling.size == 9:
            scaling_matrix = scaling.reshape(3, 3)
        else:
            raise ValueError("'scaling_matrix' must contain either 3 or 9 integers (for 3×3 transformation matrix).")

        logger.info(f"Scaling matrix:\n{scaling_matrix}")

        # ===== Build supercell =====
        stru.make_supercell(scaling_matrix)

        # ===== Output =====
        basic_tools.ensure_directory(output_path, True)
        structure_io.write_structures(stru,output_path,True,fmt="vasp",direct=True)

        logger.info(f"Supercell written to: {output_path}")
        logger.info(f"Lattice vectors (Å):\n{stru.lattice.matrix}")
        logger.info("SuperCell done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("SuperCell failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# User interface functions
# -----------------------------------------------------
def GenerateInputFile():
    """Generate default input file"""
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    """Interactive mode"""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    SuperCell(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure scaling_matrix", args
    )
    SuperCell(params)
