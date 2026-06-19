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
    "function": "SE/DeleteAtoms",
    "input_structure": "POSCAR",
    "select_method": "coordinate",  # coordinate / layer / height
    "position": "0.5 0.5 0.5",     # for coordinate mode
    "is_frac": "True",             # position is fractional?
    "tolerance": "0.001",          # for layer mode
    "delete_region": "1",          # layer indices (1-based) or height range "low high" (Angstrom)
    "output": "POSCAR_delete",
}


def _check_within_tolerance(target: float, refs: List[float], tol: float) -> bool:
    return any(abs(target - r) <= tol for r in refs)


# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def DeleteAtoms(params_dict: Dict[str, Any] = None) -> None:
    """Delete atoms by coordinate / layer / height selection."""

    params = composite_tools.format_parameters(
        basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    )

    logger.info(output_utils.SEP)
    logger.info("DeleteAtoms started")
    logger.info("Three modes: coordinate (nearest atom), layer (by z-frac layers), height (by z-Angstrom range)")

    try:
        stru = structure_io.read_single_structure(params["input_structure"])
        stru = math_tools.normalize_positions(stru)
        output = Path(params["output"])
        method = params["select_method"]

        # -------------------------------------------------
        # Select atoms to delete
        # -------------------------------------------------
        if method == "coordinate":
            pos = params["position"]
            is_frac = params["is_frac"]

            if is_frac:
                target = np.dot(pos, stru.lattice.matrix)
            else:
                target = np.array(pos, dtype=float)

            distances = np.linalg.norm(stru.cart_coords - target, axis=1)
            remove_idx = int(np.argmin(distances))
            remove_indices = [remove_idx]
            logger.info(f"Nearest atom at index {remove_idx}, distance = {distances[remove_idx]:.3f} A")

        elif method == "layer":
            tol = float(params["tolerance"])
            indices = params["delete_region"]
            target_layers = composite_tools.identify_atom_layers(stru, axis=2, tol=tol, indices=indices)

            remove_indices = []
            for i, site in enumerate(stru):
                if _check_within_tolerance(site.frac_coords[2], target_layers, tol):
                    remove_indices.append(i)

            logger.info(f"Layer centers: {[f'{c:.4f}' for c in target_layers]}, {len(remove_indices)} atoms selected")

        elif method == "height":
            low, high = params["delete_region"]
            remove_indices = []
            for i, site in enumerate(stru):
                z = site.coords[2]
                if low <= z <= high:
                    remove_indices.append(i)

            logger.info(f"Height range [{low:.2f}, {high:.2f}] A, {len(remove_indices)} atoms selected")

        else:
            raise ValueError(f"Unknown select_method: {method}")

        # -------------------------------------------------
        # Delete and output
        # -------------------------------------------------
        stru.remove_sites(remove_indices)
        stru.sort()

        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(stru, str(output), True, "vasp", direct=True)

        logger.info(f"{len(remove_indices)} atom(s) removed, written to: {output}")
        logger.info("DeleteAtoms done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("DeleteAtoms failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# -----------------------------------------------------
# User interface
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    DeleteAtoms(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure select_method position", args
    )
    DeleteAtoms(params)
