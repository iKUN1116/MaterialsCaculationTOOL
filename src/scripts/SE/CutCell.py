#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any
from pymatgen.core import Structure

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
    "function": "SE/CutCell",
    "input_structure": "POSCAR",
    "normal_direction": "y",         # cut direction (a/b/c or x/y/z)
    "cut_fraction": "0.5",           # unified fraction for both lattice and atoms
    "output": "POSCAR_Cut"
}

# ----------------------------------------
# Main Function
# ----------------------------------------
def CutCell(params_dict: Dict[str, Any] = None):
    """Cut a slab from the unit cell by first expanding (2x) along the target
    direction, then extracting the middle portion at the given fraction.
    Atom fractional coordinates are remapped to the new lattice automatically.
    """
    # ===== Parse parameters =====
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("CutCell started")

    try:
        input_file = Path(params["input_structure"])
        output_path = Path(params["output"])
        cut_fraction = float(params["cut_fraction"])

        # ===== Validate parameters =====
        if not 0 < cut_fraction < 1:
            raise ValueError("cut_fraction must be between 0 and 1.")

        # ===== Load and normalize structure =====
        structure = structure_io.read_single_structure(input_file)
        structure = math_tools.normalize_positions(structure)
        axis = math_tools.parse_direction(params["normal_direction"])

        logger.info(f"Start cutting structure along {'abc'[axis]} axis")
        logger.info(f"Cut fraction = {cut_fraction:.3f}")

        # ===== Expand 2x along cut direction =====
        # make_supercell mutates the original, so capture lattice first
        original_lattice = structure.lattice.matrix.copy()
        scaling = [1, 1, 1]
        scaling[axis] = 2
        supercell = structure.make_supercell(scaling)
        supercell = math_tools.normalize_positions(supercell)

        # Fix fractional coords near 1 (periodic boundary)
        for site in supercell:
            if np.isclose(site.frac_coords[axis], 1.0, atol=1e-6):
                site.frac_coords[axis] = 0.0

        # ===== Cut middle slab from supercell =====
        lo = 0.25
        hi = 0.25 + cut_fraction / 2

        frac_coords = np.array([s.frac_coords for s in supercell])
        mask = (frac_coords[:, axis] > lo) & (frac_coords[:, axis] <= hi)
        selected_indices = np.where(mask)[0]

        if len(selected_indices) == 0:
            raise ValueError("No atoms selected — check cut_fraction or direction.")
        logger.info(f"Selected {len(selected_indices)} atoms.")

        # ===== New lattice = original_lattice * cut_fraction =====
        new_lattice = original_lattice.copy()
        new_lattice[axis] *= cut_fraction

        # ===== Remap atom coords to new lattice =====
        species, new_frac_coords = [], []
        for idx in selected_indices:
            site = supercell[idx]
            fc = site.frac_coords.copy()
            fc[axis] = (fc[axis] - lo) / (cut_fraction / 2)
            fc[axis] = np.clip(fc[axis], 0, 1)
            species.append(site.species)
            new_frac_coords.append(fc)

        new_structure = Structure(
            new_lattice, species, new_frac_coords, coords_are_cartesian=False
        )
        new_structure.merge_sites()
        new_structure.sort()

        # ===== Output =====
        basic_tools.ensure_directory(output_path, True)
        structure_io.write_structures(new_structure, str(output_path), True, "vasp", direct=True)

        logger.info(f"New structure saved -> {output_path}")
        logger.info(f"New lattice (A): {np.round(new_structure.lattice.abc, 3)}")
        logger.info(f"Total atoms: {len(new_structure)}")
        logger.info("CutCell done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("CutCell failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# ----------------------------------------
# User Interface
# ----------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    CutCell(params)

def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure normal_direction", args
    )
    CutCell(params)
