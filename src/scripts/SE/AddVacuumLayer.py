#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

from pymatgen.core import Structure, Lattice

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
    "function": "SE/AddVacuumLayer",
    "input_structure": "POSCAR",
    "direction": "c",           # a / b / c
    "vacuum_thickness": "10.0",  # Angstrom
    "output": "POSCAR_vacuum",
}


def AddVacuumLayer(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("AddVacuumLayer started")

    try:
        input_file = params["input_structure"]
        direction = params["direction"].strip().lower()
        vacuum = float(params["vacuum_thickness"])
        output = Path(params["output"])

        stru = structure_io.read_single_structure(input_file)
        stru = math_tools.normalize_positions(stru)

        # ---- Extract Cartesian coordinates ----
        cart_coords = stru.cart_coords.copy()
        species = [site.species for site in stru]
        site_props = stru.site_properties

        # ---- Expand lattice ----
        lat = stru.lattice.matrix.copy()
        dir_idx = {"a": 0, "b": 1, "c": 2}[direction]
        lat[dir_idx] *= (np.linalg.norm(lat[dir_idx]) + vacuum) / np.linalg.norm(lat[dir_idx])

        # ---- Rebuild structure ----
        new_stru = Structure(
            Lattice(lat),
            species,
            cart_coords,
            coords_are_cartesian=True,
            site_properties=site_props,
        )
        new_stru = math_tools.normalize_positions(new_stru)
        new_stru.sort()

        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(new_stru, str(output), True, "vasp", direct=True)

        logger.info(f"Vacuum layer ({vacuum} A) added along {direction}")
        logger.info(f"Output: {output}")
        logger.info("AddVacuumLayer done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("AddVacuumLayer failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    AddVacuumLayer(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure vacuum_thickness", args
    )
    AddVacuumLayer(params)
