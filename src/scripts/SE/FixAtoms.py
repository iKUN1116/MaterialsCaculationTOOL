# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pathlib import Path
from typing import Dict, Any, List

from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Default parameters
# -----------------------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/FixAtoms",
    "input_structure": "POSCAR",
    "select_by_layer": "True",               # True: layer, False: height
    "tolerance": "0.001",
    "selective_group": "1",                  # layer index OR "0.2 0.4"
    "selective_group_dynamics": "False False False",
    "unselective_group_dynamics": "True True True",
    "output": "POSCAR_Fix"
}


def check_within_tolerance(target: float, refs: List[float], tol: float) -> bool:
    """Check whether target value is close to any reference value."""
    return any(abs(target - r) <= tol for r in refs)


# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def FixAtoms(params_dict: Dict[str, Any] = None) -> None:
    """Fix atoms using selective dynamics (by layer or height)."""

    params = composite_tools.format_parameters(
        basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    )

    logger.info(output_utils.SEP)
    logger.info("FixAtoms started")

    try:
        stru = structure_io.read_single_structure(params["input_structure"])
        stru = math_tools.normalize_positions(stru)

        axis = 2
        tol = float(params["tolerance"])
        select_by_layer = params["select_by_layer"]

        indices = params["selective_group"]
        dyn_selected = params["selective_group_dynamics"]
        dyn_unselected = params["unselective_group_dynamics"]
        output = Path(params["output"])

        # -------------------------------------------------
        # Prepare selection rule
        # -------------------------------------------------
        if select_by_layer:
            target_layers = composite_tools.identify_atom_layers(stru, axis, tol, indices)
        else:
            low, high = indices

        selective_dyn = []

        # -------------------------------------------------
        # Assign selective dynamics
        # -------------------------------------------------
        for site in stru:

            if select_by_layer:
                z = site.frac_coords[axis]
                selected = check_within_tolerance(z, target_layers, tol)

            else:
                z = site.coords[axis]
                selected = low <= z <= high

            selective_dyn.append(dyn_selected if selected else dyn_unselected)

        # -------------------------------------------------
        # Output
        # -------------------------------------------------
        stru.add_site_property("selective_dynamics", selective_dyn)

        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(stru, str(output), True, "vasp", direct=True)

        logger.info(f"Fixed-atom structure written to: {output}")
        logger.info("FixAtoms done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("FixAtoms failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# User interface
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    FixAtoms(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure selective_group", args
    )
    FixAtoms(params)
