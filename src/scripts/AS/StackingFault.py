#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Any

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
    "function": "AS/StackingFault",
    "have_vacuum": "False",              # True: move atoms only
    "input_structure": "POSCAR",
    "keep_a": "True",
    "output": "move",
    "select_by_layer": "True",            # True: by layer / False: by height
    "num_slip_steps": "25",
    "slip_direction": "1 0 0",            # lattice vector
    "tolerance": 0.001,
    "slip_region": "0",
    "selective_group": "-1 1",
    "selective_group_dynamics": "False True True",
    "unselective_group_dynamics": "True True True",
}

# -----------------------------------------------------
# Utility functions
# -----------------------------------------------------
def check_within_tolerance(target: float, refs: List[float], tol: float) -> bool:
    return any(abs(target - v) <= tol for v in refs)

def identify_atom_layers(structure: Structure, axis: int, tol: float, indices: List[int]) -> List[float]:
    return composite_tools.identify_atom_layers(structure,axis,tol,indices)
    
def write_poscar(structure: Structure, output_dir: Path, step: int, step_vec, direct: bool = True):
    step_dir = output_dir / f"strain_{step}"
    basic_tools.ensure_directory(step_dir, False)
    structure_io.write_structures(structure, str(step_dir / "POSCAR"), True, "vasp", direct=direct)
    with open(step_dir / "strain.txt", "w") as f:
        f.write(str(np.linalg.norm(step_vec)))

# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def StackingFault(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("StackingFault started")

    try:
        # --------------------------------------------------
        # Load structure
        # --------------------------------------------------
        stru = structure_io.read_single_structure(params["input_structure"])
        stru = composite_tools.rotate_to_lower_triangular(stru)
        stru = math_tools.normalize_positions(stru)

        axis = 2
        tol = params["tolerance"]
        have_vacuum = params["have_vacuum"]
        num_steps = int(params["num_slip_steps"])
        output_dir = Path(params["output"])
        keep_a = params["keep_a"]

        # --------------------------------------------------
        # Slip vector (computed from original structure)
        # --------------------------------------------------
        slip_dir = np.array(params["slip_direction"])
        lattice = stru.lattice.matrix.copy()

        total_slip_vec = (
            lattice[0] * slip_dir[0]
            + lattice[1] * slip_dir[1]
            + lattice[2] * slip_dir[2]
        )
        step_vec = total_slip_vec / num_steps

        # Rotation target direction
        target_vec = np.array([1.0, 0.0, 0.0])

        def rotate_final_structure(structure):
            return math_tools.rotate_align_vector(
                structure=structure,
                vec_from=total_slip_vec,
                vec_to=target_vec
            )

        # --------------------------------------------------
        # Cache structure data
        # --------------------------------------------------
        species = [s.species for s in stru]
        coords_cart = [s.coords for s in stru]
        frac_coords = [s.frac_coords for s in stru]

        # --------------------------------------------------
        # Selective dynamics
        # --------------------------------------------------
        selective_dyn = []

        if params["select_by_layer"]:
            selected_layers = identify_atom_layers(
                stru, axis, tol, params["selective_group"]
            )
            for fc in frac_coords:
                selective_dyn.append(
                    params["selective_group_dynamics"]
                    if check_within_tolerance(fc[axis], selected_layers, tol)
                    else params["unselective_group_dynamics"]
                )
        else:
            low, high = map(float, params["selective_group"])
            for coord in coords_cart:
                selective_dyn.append(
                    params["selective_group_dynamics"]
                    if low <= coord[axis] <= high
                    else params["unselective_group_dynamics"]
                )

        # --------------------------------------------------
        # Core slipping logic
        # --------------------------------------------------
        if params["select_by_layer"]:

            slip_region = identify_atom_layers(
                stru, axis, tol, params["slip_region"]
            )

            if have_vacuum:
                logger.info("Mode: layer + vacuum")

                for i in range(num_steps + 1):
                    slip_vec = step_vec * i
                    atoms_cart = []

                    for fc, coord in zip(frac_coords, coords_cart):
                        atoms_cart.append(
                            coord + slip_vec
                            if check_within_tolerance(fc[axis], slip_region, tol)
                            else coord
                        )

                    new_stru = Structure(
                        lattice,
                        species,
                        atoms_cart,
                        coords_are_cartesian=True,
                    )
                    if keep_a:
                        new_stru = rotate_final_structure(new_stru)
                    new_stru.add_site_property("selective_dynamics", selective_dyn)
                    write_poscar(new_stru, output_dir, i, slip_vec, direct=have_vacuum)

            else:
                logger.info("Mode: layer + no-vacuum")

                orig_lat = lattice.copy()
                slip_iface_vals = identify_atom_layers(
                    stru, axis, tol, params["slip_region"]
                )
                slip_iface = np.mean(slip_iface_vals) if slip_iface_vals else 0.0

                atoms_frac = [fc.copy() for fc in frac_coords]
                for fc in atoms_frac:
                    fc[axis] -= slip_iface

                temp = Structure(
                    orig_lat,
                    species,
                    atoms_frac,
                    coords_are_cartesian=False,
                )

                temp = math_tools.normalize_positions(temp)
                atoms_cart_ref = [s.coords for s in temp]

                for i in range(num_steps + 1):
                    slip_vec = step_vec * i
                    new_lat = orig_lat.copy()
                    new_lat[axis] = orig_lat[axis] + slip_vec

                    new_stru = Structure(
                        new_lat,
                        species,
                        atoms_cart_ref,
                        coords_are_cartesian=True,
                    )
                    if keep_a:
                        new_stru = rotate_final_structure(new_stru)
                    new_stru.add_site_property("selective_dynamics", selective_dyn)
                    write_poscar(new_stru, output_dir, i, slip_vec, direct=have_vacuum)

        else:

            slip_low, slip_high = map(float, params["slip_region"])

            if have_vacuum:
                logger.info("Mode: height + vacuum")

                for i in range(num_steps + 1):
                    slip_vec = step_vec * i
                    atoms_cart = []

                    for coord in coords_cart:
                        atoms_cart.append(
                            coord + slip_vec
                            if slip_low <= coord[axis] <= slip_high
                            else coord
                        )

                    new_stru = Structure(
                        lattice,
                        species,
                        atoms_cart,
                        coords_are_cartesian=True,
                    )
                    if keep_a:
                        new_stru = rotate_final_structure(new_stru)
                    new_stru.add_site_property("selective_dynamics", selective_dyn)
                    write_poscar(new_stru, output_dir, i, slip_vec, direct=have_vacuum)

            else:
                logger.info("Mode: height + no-vacuum")

                orig_matrix = lattice.copy()
                slip_region = float(params["slip_region"])
                slip_region /= orig_matrix[axis][axis]

                atoms_frac = [fc.copy() for fc in frac_coords]
                for fc in atoms_frac:
                    fc[axis] -= slip_region

                temp_stru = Structure(
                    orig_matrix,
                    species,
                    atoms_frac,
                    coords_are_cartesian=False,
                )

                temp_stru = math_tools.normalize_positions(temp_stru)
                atoms_cart_ref = [s.coords for s in temp_stru]

                for i in range(num_steps + 1):
                    slip_vec = step_vec * i
                    new_lat = orig_matrix.copy()
                    new_lat[axis] = orig_matrix[axis] + slip_vec

                    new_stru = Structure(
                        new_lat,
                        species,
                        atoms_cart_ref,
                        coords_are_cartesian=True,
                    )
                    if keep_a:
                        new_stru = rotate_final_structure(new_stru)
                    new_stru.add_site_property("selective_dynamics", selective_dyn)
                    write_poscar(new_stru, output_dir, i, slip_vec, direct=have_vacuum)

        logger.info(
            f"Generated {num_steps} stacking-fault structures "
            f"in '{params['output']}'"
        )
        logger.info("StackingFault done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("StackingFault failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# Interfaces
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    StackingFault(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure num_slip_steps slip_direction", args
    )
    StackingFault(params)
