#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

from pymatgen.core import Structure
from pymatgen.core import Structure
from pymatgen.core.operations import SymmOp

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
    "function": "SE/RotateStructure",
    "input_structure": "POSCAR",
    "rotation_angle": "0.0",     # degree
    "rotation_axis": "z",        # x/y/z, a/b/c, or "1 1 0"
    "output": "POSCAR_Rotated",
}

# ============================================================
# Parse rotation axis
# ============================================================
def parse_rotation_axis(structure: Structure, axis_str: str) -> np.ndarray:
    axis_str = axis_str.strip().lower()
    lattice = structure.lattice.matrix

    # Cartesian axes
    if axis_str in ("x", "y", "z"):
        return np.eye(3)[("x", "y", "z").index(axis_str)]

    # Lattice vectors
    if axis_str in ("a", "b", "c"):
        return lattice[("a", "b", "c").index(axis_str)]

    # Custom vector
    parts = axis_str.split()
    if len(parts) == 3:
        return np.array([float(p) for p in parts], dtype=float)

    raise ValueError(f"Invalid rotation_axis: '{axis_str}'")


# ============================================================
# Build Rodrigues rotation matrix
# ============================================================
def _rodrigues_matrix(angle_deg: float, axis: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        raise ValueError("Rotation axis cannot be zero vector.")
    axis /= norm

    angle_rad = np.deg2rad(angle_deg)
    ux, uy, uz = axis
    c = np.cos(angle_rad)
    s = np.sin(angle_rad)

    return np.array([
        [c + ux*ux*(1-c),     ux*uy*(1-c) - uz*s, ux*uz*(1-c) + uy*s],
        [uy*ux*(1-c) + uz*s,  c + uy*uy*(1-c),    uy*uz*(1-c) - ux*s],
        [uz*ux*(1-c) - uy*s,  uz*uy*(1-c) + ux*s, c + uz*uz*(1-c)],
    ])


# ============================================================
# Apply rotation via pymatgen SymmOp
# ============================================================
def rotate_structure(
    structure: Structure,
    angle_deg: float,
    axis: np.ndarray,
) -> Structure:

    if abs(angle_deg) < 1e-12:
        return structure.copy()

    R = _rodrigues_matrix(angle_deg, axis)
    stru_rot = structure.copy()
    stru_rot.apply_operation(SymmOp.from_rotation_and_translation(R))
    return stru_rot


# ============================================================
# Main MCT function
# ============================================================
def RotateStructure(params_dict: Dict[str, Any] = None) -> None:

    # -------- Parameter parsing --------
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("RotateStructure started")

    try:
        input_file = params["input_structure"]
        angle = float(params["rotation_angle"])
        axis_str = params["rotation_axis"]
        output = Path(params["output"])

        # -------- Load structure --------
        stru = structure_io.read_single_structure(input_file)
        stru = math_tools.normalize_positions(stru)

        # -------- Rotation --------
        axis = parse_rotation_axis(stru, axis_str)
        stru_rot = rotate_structure(stru, angle, axis)

        # -------- Post-process --------
        stru_rot = math_tools.normalize_positions(stru_rot)
        stru_rot.sort()
        stru_rot = composite_tools.enforce_positive_basis(stru_rot)

        # -------- Output --------
        basic_tools.ensure_directory(output, True)
        structure_io.write_structures(stru_rot, str(output), True, "vasp", direct=True)

        logger.info(f"Rotated structure written to: {output}")
        logger.info("RotateStructure done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("RotateStructure failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# -----------------------------------------------------
# User interfaces
# -----------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    RotateStructure(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure rotation_angle rotation_axis", args
    )
    RotateStructure(params)
