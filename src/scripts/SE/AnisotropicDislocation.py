import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

from pymatgen.core import Lattice, Structure

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, structure_io, output_utils
from utils.anisotropic_dislocation_tools import (
    cubic_elastic_constants, voigt_to_tensor, apply_aniso_dislocation,
)

# Re-use isotropic helper functions
from scripts.SE.IsotropicDislocation import (
    _parse_direction, _parse_core_position, _adjust_box,
)

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Default parameters
# -----------------------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/AnisotropicDislocation",
    "input_structure": "POSCAR",
    "dislocation_type": "edge",             # screw / edge / edge_add / edge_rm / mixed
    "burgers_vector": "2.86",               # 3D vector in Å: "bx by bz"
    "dislocation_line": "z",                # x, y, z
    "slip_plane_normal": "y",               # x, y, z
    "core_position": "0.0 0.0",             # 2 values in plane ⟂ line
    "core_frac": "False",
    "C11": "243.3",                         # cubic elastic constants (GPa)
    "C12": "145.0",
    "C44": "119.0",
    # Or provide full Voigt: C11 C22 C33 C23 C31 C12 C44 C55 C66
    "output": "POSCAR_aniso_dislocation",
}


# -----------------------------------------------------
# Elastic constant parsing
# -----------------------------------------------------

def _parse_elastic_tensor(params: dict) -> np.ndarray:
    """Build the 9×9 stiffness tensor from input parameters.

    Supports two modes:
      - Cubic:  provide C11, C12, C44
      - Full:   provide all 9 Voigt constants
    """
    has_full = all(k in params for k in
                   ["C11", "C22", "C33", "C23", "C31", "C12", "C44", "C55", "C66"])
    has_cubic = ("C11" in params and "C12" in params and "C44" in params
                 and "C22" not in params)

    if has_full:
        return voigt_to_tensor(
            C11=float(params["C11"]), C22=float(params["C22"]), C33=float(params["C33"]),
            C23=float(params["C23"]), C31=float(params["C31"]), C12=float(params["C12"]),
            C44=float(params["C44"]), C55=float(params["C55"]), C66=float(params["C66"]),
        )
    elif has_cubic:
        voigt = cubic_elastic_constants(
            float(params["C11"]), float(params["C12"]), float(params["C44"]),
        )
        return voigt_to_tensor(**voigt)
    else:
        raise ValueError(
            "Elastic constants required.  Provide either:\n"
            "  - Cubic: C11, C12, C44\n"
            "  - Full Voigt: C11 C22 C33 C23 C31 C12 C44 C55 C66"
        )


# -----------------------------------------------------
# Half-plane manipulation (anisotropic conventions)
# -----------------------------------------------------

def _rigid_shift_aniso(
    stru: Structure,
    core_pos: np.ndarray,
    e_x: np.ndarray,
    e_y: np.ndarray,
    b_scalar: float,
    bsign: float,
    dtype: str,
) -> None:
    """Rigid-body shifts for anisotropic dislocations.

    atomsk anisotropic conventions:
      - edge / screw:  **no rigid shifts**
      - edge_rm:       pre-shift = -|b|  (full magnitude! not -|b|/2)
      - edge_add:      pre-shift = +|b|  for atoms on bsign·y ≥ 0 side
    """
    coords = stru.cart_coords
    r_vec = coords - core_pos
    x_local = np.dot(r_vec, e_x)
    y_local = np.dot(r_vec, e_y)

    if dtype == "edge_rm":
        # atomsk: P(a1) >= pos+0.1, bsign·y <= 0  →  -|b|
        mask = (x_local >= 0.1) & (bsign * y_local <= 0)
        delta = -b_scalar  # -|b| (not -|b|/2!)
        logger.info("  edge_rm pre-shift (aniso): %d atoms, -|b| = %.3f Å",
                    mask.sum(), delta)

    elif dtype == "edge_add":
        # atomsk: P(a1) >= pos, bsign·y >= 0  →  +|b|
        mask = (x_local >= 0) & (bsign * y_local >= 0)
        delta = b_scalar  # +|b| (not +|b|/2!)
        logger.info("  edge_add pre-shift (aniso): %d atoms, +|b| = %.3f Å",
                    mask.sum(), delta)

    else:
        # edge / screw / mixed: no rigid shifts in anisotropic mode
        return

    for i in np.where(mask)[0]:
        stru[i].coords += delta * e_x


def _edge_rm_aniso(
    stru: Structure, core_pos: np.ndarray,
    e_x: np.ndarray, e_y: np.ndarray, b_scalar: float, bsign: float,
) -> Structure:
    """edge_rm — anisotropic: remove half-plane slab, shrink box."""
    coords = stru.cart_coords
    r_vec = coords - core_pos
    x_local = np.dot(r_vec, e_x)
    y_local = np.dot(r_vec, e_y)

    # Remove atoms in [0, |b|) along e_x, on bsign·y ≤ 0 side
    mask = (x_local >= 0) & (x_local < b_scalar) & (bsign * y_local <= 0)
    remove_idx = np.where(mask)[0]

    if len(remove_idx) == 0:
        logger.warning("edge_rm (aniso): no atoms in target slab "
                       "(0 ≤ x < %.3f Å, bsign·y ≤ 0).", b_scalar)
    else:
        stru.remove_sites(remove_idx.tolist())
        logger.info("edge_rm (aniso): removed %d atoms.", len(remove_idx))

    # atomsk: H(a1,a1) -= |b|/2  (same as isotropic for box)
    _adjust_box(stru, e_x, -b_scalar / 2.0)
    return stru


def _edge_add_aniso(
    stru: Structure, core_pos: np.ndarray,
    e_x: np.ndarray, e_y: np.ndarray, b_scalar: float, bsign: float,
) -> Structure:
    """edge_add — anisotropic: clone half-plane, expand box."""
    coords = stru.cart_coords
    r_vec = coords - core_pos
    x_local = np.dot(r_vec, e_x)
    y_local = np.dot(r_vec, e_y)

    # Clone atoms in [|b|, 2|b|) along e_x, on bsign·y ≥ 0 side
    mask = (x_local >= b_scalar) & (x_local < 2 * b_scalar) & (bsign * y_local >= 0)
    src_idx = np.where(mask)[0]

    if len(src_idx) == 0:
        logger.warning("edge_add (aniso): no atoms in source slab "
                       "(%.3f ≤ x < %.3f Å, bsign·y ≥ 0).", b_scalar, 2 * b_scalar)
    else:
        added = len(src_idx)
        for idx in src_idx:
            r = r_vec[idx]
            # atomsk aniso: Q(new, a1) = P(i, a1) - 0.75|b|
            r_new = r - 0.75 * b_scalar * e_x
            new_coord = core_pos + r_new
            stru.append(species=stru[idx].specie, coords=new_coord,
                        coords_are_cartesian=True, validate_proximity=False)
        logger.info("edge_add (aniso): cloned %d atoms.", added)

    # atomsk: H(a1,a1) += |b|/2
    _adjust_box(stru, e_x, b_scalar / 2.0)
    return stru


# -----------------------------------------------------
# Main function
# -----------------------------------------------------

def AnisotropicDislocation(params_dict: Dict[str, Any] = None) -> None:
    """Insert a straight dislocation via the anisotropic Stroh formalism."""

    params = composite_tools.format_parameters(
        basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    )

    logger.info(output_utils.SEP)
    logger.info("AnisotropicDislocation started")

    try:
        input_path = Path(params["input_structure"])
        output_path = Path(params["output"])

        stru = structure_io.read_single_structure(input_path)

        dtype = str(params["dislocation_type"]).strip().lower()
        if dtype not in ("screw", "edge", "edge_add", "edge_rm", "mixed"):
            raise ValueError(
                f"dislocation_type must be 'screw', 'edge', 'edge_add', "
                f"'edge_rm', or 'mixed'; got '{dtype}'"
            )

        # --- Parse directions ---
        line_str = str(params["dislocation_line"]).strip().lower()
        slip_str = str(params["slip_plane_normal"]).strip().lower()
        if line_str == slip_str:
            raise ValueError(
                f"dislocation_line and slip_plane_normal must differ, "
                f"got '{line_str}' for both."
            )
        line_dir = _parse_direction(line_str)
        slip_normal = _parse_direction(slip_str)

        # --- Parse Burgers vector (aniso always uses 3D vector) ---
        b_raw = params["burgers_vector"]
        if isinstance(b_raw, (list, tuple)):
            b_parsed = [float(x) for x in b_raw]
        else:
            b_parsed = [float(b_raw)]

        if len(b_parsed) == 1:
            # Scalar → edge component along slip direction
            b_mag = b_parsed[0]
            # Slip direction = remaining positive Cartesian axis (atomsk convention)
            line_idx = int(np.argmax(np.abs(line_dir)))
            slip_idx_i = int(np.argmax(np.abs(slip_normal)))
            a1_idx = 3 - line_idx - slip_idx_i
            burgers = np.zeros(3)
            burgers[a1_idx] = b_mag
        elif len(b_parsed) == 3:
            burgers = np.array(b_parsed, dtype=float)
        else:
            raise ValueError(
                f"burgers_vector expects 1 (scalar) or 3 (bx by bz) values. "
                f"Got {len(b_parsed)}: {b_parsed}"
            )

        # --- Parse elastic tensor ---
        C_tensor = _parse_elastic_tensor(params)

        # --- Core position ---
        core_str = params["core_position"]
        core_pos = _parse_core_position(core_str, line_dir, stru,
                                        is_frac=params["core_frac"])

        is_edge_type = dtype in ("edge", "edge_add", "edge_rm")

        logger.info("  Type:       %s", dtype)
        logger.info("  Burgers:    %s Å  (|b|=%.3f Å)", burgers,
                    np.linalg.norm(burgers))
        logger.info("  Line dir:   %s", line_dir)
        logger.info("  Slip norm:  %s", slip_normal)
        logger.info("  Core (cart):%s", core_pos)

        # --- Local frame (atomsk-convention) ---
        if is_edge_type:
            line_idx = int(np.argmax(np.abs(line_dir)))
            slip_idx_i = int(np.argmax(np.abs(slip_normal)))
            e_x_idx = 3 - line_idx - slip_idx_i
            e_x = np.eye(3)[e_x_idx]
            e_y = slip_normal
            b_scalar = float(np.linalg.norm(burgers))
            bsign = 1.0 if np.dot(burgers, e_x) >= 0 else -1.0

        # --- Half-plane manipulation ---
        if dtype == "edge_rm":
            stru = _edge_rm_aniso(stru, core_pos, e_x, e_y, b_scalar, bsign)
        elif dtype == "edge_add":
            stru = _edge_add_aniso(stru, core_pos, e_x, e_y, b_scalar, bsign)

        # --- Rigid-body shifts (aniso: different magnitudes, only for _rm/_add) ---
        if is_edge_type:
            _rigid_shift_aniso(stru, core_pos, e_x, e_y, b_scalar, bsign, dtype)

        # --- Apply anisotropic displacement ---
        stru = apply_aniso_dislocation(
            structure=stru,
            burgers_vector=burgers,
            C_tensor=C_tensor,
            dislocation_line=line_dir,
            slip_plane_normal=slip_normal,
            core_position=core_pos,
        )

        # --- Write ---
        basic_tools.ensure_directory(output_path, True)
        structure_io.write_structures(stru, output_path, True, fmt="vasp")

        logger.info("Dislocated structure written to: %s", output_path)
        logger.info("AnisotropicDislocation done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("AnisotropicDislocation failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# -----------------------------------------------------
# User interface
# -----------------------------------------------------
def GenerateInputFile():
    """Generate default input file section."""
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    """Interactive parameter input."""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    AnisotropicDislocation(params)


def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS,
        "input_structure dislocation_type burgers_vector dislocation_line "
        "slip_plane_normal core_position",
        args,
    )
    AnisotropicDislocation(params)
