# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import random
import numpy as np
from pathlib import Path
from typing import Dict, Any, List

from pymatgen.core import Element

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
    "function": "AS/ReplaceRandomAtoms",
    "input_structure": "POSCAR",
    "target_element": "Zn",
    "replacement_element": "Li",
    "select_by_layer": "True",
    "replace_ratio": "0.2",
    "num_structures": "5",
    "tolerance": "0.001",
    "selective_group": "-1",
    "random_seed": "42",
    "output": "POSCAR_Replaced",
}

def check_within_tolerance(target: float, refs: List[float], tol: float) -> bool:
    return any(abs(target - v) <= tol for v in refs)

# ============================================================
# Main MCT function
# ============================================================
def ReplaceRandomAtoms(params_dict: Dict[str, Any] = None) -> None:
    """
    Generate multiple random structures by replacing target atoms
    within a fractional-coordinate region.
    """

    # -------- parameter parsing --------
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("ReplaceRandomAtoms started")

    try:
        input_file = params["input_structure"]
        target = params["target_element"]
        replacement = params["replacement_element"]
        select_by_layer = params["select_by_layer"]
        ratio = float(params["replace_ratio"])
        n_struct = int(params["num_structures"])
        tol = float(params["tolerance"])
        selective_group = params["selective_group"]
        seed = int(params["random_seed"])
        output_base = Path(params["output"])
        axis = 2

        if isinstance(target, str):
           target = [target]

        # -------- collect candidate atoms --------
        if not (0.0 < ratio <= 1.0):
            raise ValueError("replace_ratio must be in (0, 1].")
        if n_struct <= 0:
            raise ValueError("num_structures must be positive.")

        if not select_by_layer:
            if not (selective_group[0] < selective_group[1]):
                raise ValueError("selective_group must satisfy min < max.")

        # -------- load structure --------
        structure = structure_io.read_single_structure(input_file)
        structure = composite_tools.rotate_to_lower_triangular(structure)
        structure = math_tools.normalize_positions(structure)

        # -------- collect candidate atoms --------
        if select_by_layer:
            candidate_layers = composite_tools.identify_atom_layers(
                structure, axis, tol, selective_group
            )

            candidate_indices = [
                i for i, site in enumerate(structure)
                if site.species_string in target
                and check_within_tolerance(site.frac_coords[axis], candidate_layers, tol)
            ]
        else:
            candidate_indices = [
                i for i, site in enumerate(structure)
                if site.species_string in target
                and selective_group[0] <= site.coords[axis] <= selective_group[1]
            ]

        n_candidates = len(candidate_indices)
        if n_candidates == 0:
            raise RuntimeError("No target atoms found in the specified region.")

        n_replace = max(1, int(round(n_candidates * ratio)))
        n_replace = min(n_replace, n_candidates)

        logger.info(f"Found {n_candidates} candidate atoms.")
        logger.info(f"Each structure replaces {n_replace} atoms.")

        # -------- generate structures --------
        for i in range(n_struct):
            random.seed(seed + i)

            stru = structure.copy()
            replace_indices = random.sample(candidate_indices, n_replace)

            for idx in replace_indices:
                stru.replace(idx, Element(replacement))
            stru = math_tools.normalize_positions(stru)
            stru.sort()

            if n_struct == 1:
               basic_tools.ensure_directory(output_base, True)
               structure_io.write_structures(stru,output_base,True,fmt="vasp",direct=True)
               break
            output_path = output_base / f"{i}" / "POSCAR"
            basic_tools.ensure_directory(output_path, True)
            structure_io.write_structures(stru,output_path,True,fmt="vasp",direct=True)

            logger.info(f"Generated structure {i + 1}/{n_struct} → {output_path}")

        logger.info("ReplaceRandomAtoms done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("ReplaceRandomAtoms failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# User interfaces
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    ReplaceRandomAtoms(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure target_element replacement_element replace_ratio", args
    )
    ReplaceRandomAtoms(params)
