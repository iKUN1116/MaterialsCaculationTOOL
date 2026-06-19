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
    "function": "AS/GammaSurface",
    "have_vacuum": "False",              # True: move atoms only
    "input_structure": "POSCAR",
    "output": "move",
    "select_by_layer": "True",            # True: by layer / False: by height
    "num_points": "10 10",
    "tolerance": "0.001",
    "slip_area": "0 1 0 1",
    "slip_region": "0",
    "selective_group": "1-500",
    "selective_group_dynamics": "True True True",
    "unselective_group_dynamics": "False False False",
}

# -----------------------------------------------------
# Utility functions
# -----------------------------------------------------
def check_within_tolerance(target: float, refs: List[float], tol: float) -> bool:
    return any(abs(target - v) <= tol for v in refs)

def identify_atom_layers(structure: Structure, axis: int, tol: float, indices: List[int]) -> List[float]:
    return composite_tools.identify_atom_layers(structure,axis,tol,indices)

def write_poscar(structure: Structure, output_dir: Path, step: int, step_vec1, step_vec2, direct: bool = True):
    step_dir = output_dir / f"strain_{step}"
    basic_tools.ensure_directory(step_dir, False)
    structure_io.write_structures(structure, str(step_dir / "POSCAR"), True, "vasp", direct=direct)
    with open(step_dir / "strain.txt", "w") as f:
        f.write(f"{step_vec1}  {step_vec2}")

def GammaSurface(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("GammaSurface started")

    try:
        # -------------------- Load structure --------------------
        stru = structure_io.read_single_structure(params["input_structure"])
        stru = composite_tools.rotate_to_lower_triangular(stru)
        stru = math_tools.normalize_positions(stru)

        axis = 2
        tol = params["tolerance"]
        output_dir = Path(params["output"])
        a_scale = [params["slip_area"][0],params["slip_area"][1]]
        b_scale = [params["slip_area"][2],params["slip_area"][3]]

        na, nb = params["num_points"]
        have_vacuum = params["have_vacuum"]
        select_by_layer = params["select_by_layer"]

        range_a = range(na + 1)
        range_b = range(nb + 1)

        lattice_matrix = stru.lattice.matrix.copy()
        lat_axis_vec = lattice_matrix[axis].copy()

        species = [s.species for s in stru]
        coords_cart = np.array([s.coords for s in stru])
        frac_coords = np.array([s.frac_coords for s in stru])

        # in-plane basis
        a_vec = lattice_matrix[0].copy() * a_scale[1] - lattice_matrix[0].copy() * a_scale[0]
        b_vec = lattice_matrix[1].copy() * b_scale[1] - lattice_matrix[1].copy() * b_scale[0]
        a_vec[1] = 0
        b_vec[0] = 0

        step_a = a_vec / na
        step_b = b_vec / nb

        # -------------------- Selective dynamics --------------------
        selective_dyn = []

        if select_by_layer:
            selected_layers = identify_atom_layers(
                stru, axis, tol, params["selective_group"]
            )
            for fc in frac_coords:
                if check_within_tolerance(fc[axis], selected_layers, tol):
                    selective_dyn.append(params["selective_group_dynamics"])
                else:
                    selective_dyn.append(params["unselective_group_dynamics"])
        else:
            low, high = map(float, params["selective_group"])
            for coord in coords_cart:
                if low <= coord[axis] <= high:
                    selective_dyn.append(params["selective_group_dynamics"])
                else:
                    selective_dyn.append(params["unselective_group_dynamics"])

        # ================= Core slipping logic =================

        if select_by_layer:

            slip_vals = identify_atom_layers(
                stru, axis, tol, params["slip_region"]
            )
            slip_iface = np.mean(slip_vals) if slip_vals else 0.0

            if have_vacuum:
                logger.info("Mode: layer + vacuum")

                for i in range_a:
                    for z in range_b:
                        slip_vec = i * step_a + z * step_b + lattice_matrix[0].copy() * a_scale[0] + lattice_matrix[1].copy() * b_scale[0]
                        new_coords = []

                        for fc, coord in zip(frac_coords, coords_cart):
                            if fc[axis] > slip_iface:
                                new_coords.append(coord + slip_vec)
                            else:
                                new_coords.append(coord)

                        new_stru = Structure(
                            lattice_matrix,
                            species,
                            new_coords,
                            coords_are_cartesian=True,
                        )

                        new_stru.add_site_property("selective_dynamics", selective_dyn)
                        write_poscar(new_stru, output_dir, f"{i}_{z}",
                                     slip_vec[0], slip_vec[1], direct=have_vacuum)

            else:
                logger.info("Mode: layer + no-vacuum")

                atoms_frac = frac_coords.copy()
                atoms_frac[:, axis] -= slip_iface

                temp = Structure(
                    lattice_matrix,
                    species,
                    atoms_frac,
                    coords_are_cartesian=False,
                )
                temp = math_tools.normalize_positions(temp)
                atoms_cart_ref = [s.coords for s in temp]

                for i in range_a:
                    for z in range_b:
                        slip_vec = i * step_a + z * step_b + lattice_matrix[0].copy() * a_scale[0] + lattice_matrix[1].copy() * b_scale[0]

                        new_lat = lattice_matrix.copy()
                        new_lat[axis] = lat_axis_vec + slip_vec

                        new_stru = Structure(
                            new_lat,
                            species,
                            atoms_cart_ref,
                            coords_are_cartesian=True,
                        )

                        new_stru.add_site_property("selective_dynamics", selective_dyn)
                        write_poscar(new_stru, output_dir, f"{i}_{z}",
                                     slip_vec[0], slip_vec[1], direct=have_vacuum)

        else:

            slip_region = float(params["slip_region"])

            if have_vacuum:
                logger.info("Mode: height + vacuum")

                for i in range_a:
                    for z in range_b:
                        slip_vec = i * step_a + z * step_b + lattice_matrix[0].copy() * a_scale[0] + lattice_matrix[1].copy() * b_scale[0]
                        new_coords = []

                        for coord in coords_cart:
                            if coord[axis] > slip_region:
                                new_coords.append(coord + slip_vec)
                            else:
                                new_coords.append(coord)

                        new_stru = Structure(
                            lattice_matrix,
                            species,
                            new_coords,
                            coords_are_cartesian=True,
                        )

                        new_stru.add_site_property("selective_dynamics", selective_dyn)
                        write_poscar(new_stru, output_dir, f"{i}_{z}",
                                     slip_vec[0], slip_vec[1], direct=have_vacuum)

            else:
                logger.info("Mode: height + no-vacuum")

                slip_frac = slip_region / lat_axis_vec[axis]

                atoms_frac = frac_coords.copy()
                atoms_frac[:, axis] -= slip_frac

                temp = Structure(
                    lattice_matrix,
                    species,
                    atoms_frac,
                    coords_are_cartesian=False,
                )
                temp = math_tools.normalize_positions(temp)
                atoms_cart_ref = [s.coords for s in temp]

                for i in range_a:
                    for z in range_b:
                        slip_vec = i * step_a + z * step_b + lattice_matrix[0].copy() * a_scale[0] + lattice_matrix[1].copy() * b_scale[0]

                        new_lat = lattice_matrix.copy()
                        new_lat[axis] = lat_axis_vec + slip_vec

                        new_stru = Structure(
                            new_lat,
                            species,
                            atoms_cart_ref,
                            coords_are_cartesian=True,
                        )

                        new_stru.add_site_property("selective_dynamics", selective_dyn)
                        write_poscar(new_stru, output_dir, f"{i}_{z}",
                                     slip_vec[0], slip_vec[1], direct=have_vacuum)

        logger.info("GammaSurface done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("GammaSurface failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# Interfaces
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    GammaSurface(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure num_points", args
    )
    GammaSurface(params)
