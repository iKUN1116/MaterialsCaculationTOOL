#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, Tuple

from pymatgen.core import Structure, Lattice

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# ----------------------------------------
# Default parameters
# ----------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/StackingInterface",
    "input_structure": "POSCAR",        # "A" or "A B"
    "merge_site": "0.01",               # Å
    "max_repeat": "10",
    "output": "POSCAR_Interface",
}

# ============================================================
# Load structures
# ============================================================
def load_two_structures(input_str: str) -> Tuple[Structure, Structure]:
    names = input_str
    if len(names) == 1:
        logger.info("Only one structure provided → using it twice.")
        stru = structure_io.read_single_structure(names[0])
        return stru.copy(), stru.copy()
    if len(names) != 2:
        raise ValueError("input_structure must be 'A' or 'A B'")
    return (structure_io.read_single_structure(names[0]),
            structure_io.read_single_structure(names[1]))

# ============================================================
# In-plane lattice matching
# ============================================================
def match_length(l_small, l_large, max_repeat, tol):
    best_n = 1
    best_err = abs(l_small - l_large) / max(l_small, l_large)

    for n in range(1, max_repeat + 1):
        err = abs(n * l_small - l_large) / max(l_small, l_large)
        if err < best_err:
            best_err = err
            best_n = n
        if err < tol:
            break
    return best_n

def auto_match_ab_supercell(stru1, stru2, max_repeat, tol):
    a1, b1, _ = stru1.lattice.abc
    a2, b2, _ = stru2.lattice.abc

    sc1 = [1, 1, 1]
    sc2 = [1, 1, 1]

    if a1 < a2:
        sc1[0] = match_length(a1, a2, max_repeat, tol)
    else:
        sc2[0] = match_length(a2, a1, max_repeat, tol)

    if b1 < b2:
        sc1[1] = match_length(b1, b2, max_repeat, tol)
    else:
        sc2[1] = match_length(b2, b1, max_repeat, tol)

    logger.info(f"Supercell 1: {sc1}")
    logger.info(f"Supercell 2: {sc2}")

    return np.diag(sc1), np.diag(sc2)

# ============================================================
# Z stacking
# ============================================================
def stack_z(stru1: Structure, stru2: Structure) -> Structure:
    lat1 = stru1.lattice.matrix
    lat2 = stru2.lattice.matrix
    a_new = 0.5 * (lat1[0] + lat2[0])
    b_new = 0.5 * (lat1[1] + lat2[1])
    c_new = lat1[2] + lat2[2]
    new_lattice = Lattice([a_new, b_new, c_new])

    c1 = np.linalg.norm(lat1[2])
    c2 = np.linalg.norm(lat2[2])
    ctot = np.linalg.norm(c_new)

    species = []
    frac = []

    for s in stru1:
        f = s.frac_coords.copy()
        f[2] *= c1 / ctot
        species.append(s.species)
        frac.append(f)

    for s in stru2:
        f = s.frac_coords.copy()
        f[2] = f[2] * (c2 / ctot) + c1 / ctot
        species.append(s.species)
        frac.append(f)

    return Structure(new_lattice, species, frac)

# ============================================================
# Main MCT function
# ============================================================
def StackingInterface(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("StackingInterface started")

    try:
        stru1, stru2 = load_two_structures(params["input_structure"])

        # ---- normalize + enforce canonical basis (CRITICAL)
        stru1 = composite_tools.enforce_positive_basis(math_tools.normalize_positions(stru1))
        stru2 = composite_tools.enforce_positive_basis(math_tools.normalize_positions(stru2))

        max_repeat = int(params["max_repeat"])
        merge_site = float(params["merge_site"])
        tol = 1e-3
        output = Path(params["output"])

        # ---- auto a/b matching
        sc1, sc2 = auto_match_ab_supercell(stru1, stru2, max_repeat, tol)
        if not np.allclose(sc1, np.eye(3)):
            stru1.make_supercell(sc1)
        if not np.allclose(sc2, np.eye(3)):
            stru2.make_supercell(sc2)

        # ---- stacking  (stru1 = substrate at bottom, stru2 = film on top)
        logger.info("Stacking: stru1 (substrate) at bottom, stru2 (film) on top (Z direction)")
        interface = stack_z(stru1, stru2)
        interface = math_tools.normalize_positions(interface)
        interface = interface.get_sorted_structure()

        # ---- merge close atoms
        if merge_site > 0:
            interface = interface.merge_sites(tol=merge_site, mode="average")

        basic_tools.ensure_directory(output, True)
        interface = composite_tools.rotate_to_lower_triangular(interface)
        structure_io.write_structures(interface, str(output), True, "vasp", direct=True)

        logger.info(f"Interface written to: {output}")
        logger.info("StackingInterface done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("StackingInterface failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# User interfaces
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    StackingInterface(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure merge_site", args
    )
    StackingInterface(params)
