# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pathlib import Path
from typing import Dict, Any

from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Default parameters
# -----------------------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/MergeAtoms",
    "input_structure": "POSCAR",
    "merge_tol": "0.5",
    "merge_mode": "average",
    "output": "POSCAR_merged"
}

# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def MergeAtoms(params_dict: Dict[str, Any] = None) -> None:
    """Merge atoms that are closer than merge_tol using pymatgen's merge_sites.

    Three merge modes are available:
      - "average": average the occupancies and fractional coordinates of merged sites.
      - "delete":  delete one of the duplicate sites.
      - "sum":     sum the occupancies of merged sites.
    """

    params = composite_tools.format_parameters(
        basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    )

    logger.info(output_utils.SEP)
    logger.info("MergeAtoms started")

    try:
        stru = structure_io.read_single_structure(params["input_structure"])
        stru = math_tools.normalize_positions(stru)

        merge_tol = float(params["merge_tol"])
        merge_mode = params["merge_mode"].lower()
        output = Path(params["output"])

        if merge_mode not in ("average", "delete", "sum"):
            raise ValueError(
                f"merge_mode must be 'average', 'delete', or 'sum'; got '{merge_mode}'"
            )

        logger.info(f"  Input structure: {params['input_structure']}")
        n_sites_before = len(stru)
        logger.info(f"  Sites before merge: {n_sites_before}")
        logger.info(f"  Merge tolerance: {merge_tol} Å")
        logger.info(f"  Merge mode: {merge_mode}")

        # Merge sites that are closer than merge_tol
        merged = stru.merge_sites(tol=merge_tol, mode=merge_mode)
        merged = math_tools.normalize_positions(merged)
        merged.sort()

        n_sites_after = len(merged)
        n_removed = n_sites_before - n_sites_after
        logger.info(f"  Sites after merge: {n_sites_after}  ({n_removed} removed)")
        if n_removed == 0:
            logger.info("  → No overlapping atoms found; structure unchanged.")

        # Output
        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(merged, str(output), True, "vasp", direct=True)

        logger.info(f"Merged structure written to: {output}")
        logger.info("MergeAtoms done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("MergeAtoms failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# -----------------------------------------------------
# User interface
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    MergeAtoms(params)

def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure merge_tol merge_mode", args
    )
    MergeAtoms(params)
