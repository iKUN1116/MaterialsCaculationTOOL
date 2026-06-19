# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pathlib import Path
import numpy as np
import os

from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/ComputeAreaVolume",
    "input_structure": "POSCAR"
}

def ComputeAreaVolume(params_dict = None):
    """
    Analyze lattice parameters and facet areas of a crystal structure.
    Supports POSCAR, CIF, and other structure file formats recognized by pymatgen.
    """
    params_dict = basic_tools.merge_default_parameters(params_dict,DEFAULT_PARAMS)

    logger.info(output_utils.SEP)
    logger.info("ComputeAreaVolume started")

    try:
        stru = structure_io.read_single_structure(params_dict["input_structure"])
        lattice = stru.lattice

        # Output lattice parameters
        logger.info("Structure Information")
        logger.info(f"  a = {lattice.a:.4f} Å")
        logger.info(f"  b = {lattice.b:.4f} Å")
        logger.info(f"  c = {lattice.c:.4f} Å")
        logger.info(f"  α = {lattice.alpha:.2f}°")
        logger.info(f"  β = {lattice.beta:.2f}°")
        logger.info(f"  γ = {lattice.gamma:.2f}°")
        logger.info(f"  Volume = {lattice.volume:.4f} Å³")

        # Lattice vectors
        a_vec, b_vec, c_vec = lattice.matrix

        # Calculate facet areas
        area_ab = np.linalg.norm(np.cross(a_vec, b_vec))
        area_bc = np.linalg.norm(np.cross(b_vec, c_vec))
        area_ac = np.linalg.norm(np.cross(a_vec, c_vec))

        logger.info("Surface Information (Å²)")
        logger.info(f"  Surface (a,b): {area_ab:.4f}")
        logger.info(f"  Surface (b,c): {area_bc:.4f}")
        logger.info(f"  Surface (a,c): {area_ac:.4f}")
        logger.info("ComputeAreaVolume done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("ComputeAreaVolume failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    ComputeAreaVolume(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure", args
    )
    ComputeAreaVolume(params)
