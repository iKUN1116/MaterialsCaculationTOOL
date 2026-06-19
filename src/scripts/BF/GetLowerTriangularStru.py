#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pymatgen.core.surface import SlabGenerator
from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

# ----------------------------------------
# Logger setup
# ----------------------------------------
logger = logging.getLogger(__name__)

# ----------------------------------------
# Default parameters
# ----------------------------------------
DEFAULT_PARAMS = {
    "function": "BF/GetLowerTriangularStru",
    "input_structure": "POSCAR",
    "output": "POSCAR_lower"
}

# ----------------------------------------
# Main format conversion function
# ----------------------------------------
def GetLowerTriangularStru(params_dict=None):

    # Parse parameters
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("GetLowerTriangularStru started")

    try:
        input_file = params["input_structure"]
        output_file = params["output"]

        # Read structure
        logger.info(f"Reading structure from: {input_file}")
        struct = structure_io.read_single_structure(input_file)
        struct = math_tools.normalize_positions(struct)

        slab_gen = SlabGenerator(
            initial_structure=struct,
            miller_index=[0,0,1],
            min_slab_size=1.0,
            min_vacuum_size=0.0,
            lll_reduce=True,
            primitive=False,
            reorient_lattice=True,
        )

        slab = slab_gen.get_slab()

        struct = composite_tools.rotate_to_lower_triangular(slab)
        basic_tools.ensure_directory(output_file, True)
        structure_io.write_structures(struct, output_file, True, fmt="vasp", direct=True)
        logger.info("GetLowerTriangularStru done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("GetLowerTriangularStru failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# ----------------------------------------
# Interactive interface
# ----------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    GetLowerTriangularStru(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure output", args
    )
    GetLowerTriangularStru(params)
