import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

from pymatgen.core import Lattice, Structure

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, isotropic_dislocation_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# -----------------------------------------------------
# Default parameters
# -----------------------------------------------------
DEFAULT_PARAMS = {
    "function": "SE/IsotropicDislocation",
    "input_structure": "POSCAR",
    "dislocation_type": "edge",          # screw / edge / edge_add / edge_rm / mixed
    "burgers_vector": "2.86",            # scalar (Å) for screw/edge/edge_add/edge_rm; "b1 b2 b3" (Å) for mixed
    "dislocation_line": "z",             # x, y, z (Cartesian)
    "slip_plane_normal": "y",            # x, y, z (Cartesian)
    "core_position": "0.0 0.0",          # 2 values: position in plane perpendicular to line
    "core_frac": "False",               # True → core_position is fractional; False → Cartesian (Å)
    "poisson": "0.33",                   # Poisson ratio (edge/edge_add/edge_rm only)
    "output": "POSCAR_iso_dislocation",
}


# -----------------------------------------------------
# Direction parsing helpers
# -----------------------------------------------------

def _parse_direction(dir_str: str) -> np.ndarray:
    """Parse a direction string to a Cartesian unit vector.

    ``x``, ``y``, ``z`` → Cartesian axes [100], [010], [001].
    """
    dir_str = dir_str.strip().lower()
    if dir_str == "x":
        return np.array([1.0, 0.0, 0.0])
    if dir_str == "y":
        return np.array([0.0, 1.0, 0.0])
    if dir_str == "z":
        return np.array([0.0, 0.0, 1.0])
    raise ValueError(
        f"Unknown direction: '{dir_str}'. Expected x, y, or z."
    )


def _parse_core_position(
    core_str: list, line_dir: np.ndarray, stru: Structure, is_frac: bool = False
) -> np.ndarray:
    """Parse core_position to a 3D Cartesian position.

    The position is specified by 2 values in the plane perpendicular to the
    dislocation line.  The third coordinate (along the line) is zero.

    Mapping (ξ = dislocation line direction):
      ξ = z  →  p1 = x,  p2 = y
      ξ = y  →  p1 = z,  p2 = x
      ξ = x  →  p1 = y,  p2 = z

    When *is_frac* is True, the two values are treated as fractional
    coordinates (relative to the corresponding box dimensions) and
    converted to Å.
    """
    parts = core_str
    if len(parts) < 2:
        raise ValueError(
            "core_position requires 2 values (p1 p2) in the plane "
            "perpendicular to the dislocation line."
        )
    p1, p2 = float(parts[0]), float(parts[1])

    if is_frac:
        box_dims = np.diag(stru.lattice.matrix)
        xi_abs = np.abs(line_dir)
        if xi_abs[2] > 0.9:       # line along z → p1=x, p2=y
            p1 *= abs(box_dims[0])
            p2 *= abs(box_dims[1])
        elif xi_abs[1] > 0.9:     # line along y → p1=z, p2=x
            p1 *= abs(box_dims[2])
            p2 *= abs(box_dims[0])
        else:                     # line along x → p1=y, p2=z
            p1 *= abs(box_dims[1])
            p2 *= abs(box_dims[2])

    # Build 3D position based on line direction
    xi_abs = np.abs(line_dir)
    if xi_abs[2] > 0.9:           # line along z → (p1, p2, 0)
        pos = np.array([p1, p2, 0.0])
    elif xi_abs[1] > 0.9:         # line along y → (p2, 0, p1)
        pos = np.array([p2, 0.0, p1])
    else:                         # line along x → (0, p1, p2)
        pos = np.array([0.0, p1, p2])

    return pos


# -----------------------------------------------------
# Half-plane manipulation (atomsk-compatible algorithm)
# -----------------------------------------------------
# Ref: atomsk src/options/opt_disloc.f90, subroutines DISLOC_XYZ
#      Local frame: e_x = slip direction (a1), e_y = slip-plane normal (a2)

def _adjust_box(stru: Structure, e_x: np.ndarray, delta: float) -> None:
    """Adjust the supercell vector most aligned with *e_x* by *delta* (Å).

    atomsk-compatible: atoms keep their Cartesian positions unchanged when
    the box is modified — only the box boundary changes, fractional coords
    are recomputed to preserve Cartesian positions.
    """
    # Save Cartesian positions (atomsk: atoms do NOT move on box change)
    cart_coords = stru.cart_coords.copy()

    matrix = stru.lattice.matrix.copy()
    axis = int(np.argmax(np.abs(e_x)))
    matrix[axis] += delta * e_x
    stru.lattice = Lattice(matrix)

    # Restore Cartesian positions → fractional coords adapt to new box
    for i, site in enumerate(stru):
        site.coords = cart_coords[i]

    axis_name = ['x', 'y', 'z'][axis]
    logger.info("  Box adjusted: lattice[%d] %+.3f Å along %s.",
                axis, delta, axis_name)


def _rigid_shift(stru: Structure, core_pos: np.ndarray,
                 e_x: np.ndarray, e_y: np.ndarray, b_mag: float,
                 bsign: float, dtype: str, when: str) -> None:
    """Apply atomsk rigid-body shifts before/after elastic displacement.

    Ref: atomsk opt_disloc.f90, DISLOC_XYZ subroutine:
      - step A (pre-elastic)  → when="pre"
      - step C (post-elastic) → when="post"

    Parameters
    ----------
    b_mag : float
        Magnitude of Burgers vector along e_x, always positive (|b|).
    bsign : float
        Sign of the Burgers vector component along e_x: +1 or -1.
        Calculated in atomsk as bsign = sign(b·e_x) (line 614).
        Determines which side of the slip plane gets the rigid shift.
    """
    coords = stru.cart_coords
    r_vec = coords - core_pos
    x_local = np.dot(r_vec, e_x)
    y_local = np.dot(r_vec, e_y)

    if dtype == "edge":
        if when == "pre":
            # x > pos, bsign*(y-pos) <= 0  →  shift RIGHT by |b|/2
            # (atomsk lines 650-652)
            mask = (x_local > 0) & (bsign * y_local <= 0)
            delta = b_mag / 2.0
        else:  # post
            # x > pos, bsign*(y-pos) >= 0  →  shift LEFT by |b|/2
            # (atomsk lines 663-665)
            mask = (x_local > 0) & (bsign * y_local >= 0)
            delta = -b_mag / 2.0

    elif dtype == "edge_rm":
        if when == "pre":
            # x >= pos+0.1, bsign*(y-pos) <= 0  →  shift LEFT by |b|/2
            # (atomsk lines 1054-1056)
            mask = (x_local >= 0.1) & (bsign * y_local <= 0)
            delta = -b_mag / 2.0
        else:  # post
            # x > pos+0.1, bsign*(y-pos) >= 0  →  shift LEFT by |b|/2
            # (atomsk lines 1068-1070)
            mask = (x_local > 0.1) & (bsign * y_local >= 0)
            delta = -b_mag / 2.0

    elif dtype == "edge_add":
        if when == "pre":
            # all original atoms with x >= pos  →  shift RIGHT by |b|/2
            # (atomsk lines 863-868, no y condition)
            mask = (x_local >= 0)
            delta = b_mag / 2.0
        else:
            return  # atomsk: no post-shift for edge_add

    else:
        return

    for i in np.where(mask)[0]:
        stru[i].coords += delta * e_x


def _edge_rm(stru: Structure, core_pos: np.ndarray,
             e_x: np.ndarray, e_y: np.ndarray, b_mag: float,
             bsign: float) -> Structure:
    """atomsk edge_rm: delete half-plane slab, then insert edge dislocation.

    Ref: atomsk opt_disloc.f90 lines 956-1004 (step 0, isotropic).

    Step 0: remove atoms in the slab [0, |b|) along e_x,
            on the bsign*y ≤ 0 side of the slip plane.
    """
    coords = stru.cart_coords
    r_vec = coords - core_pos
    x_local = np.dot(r_vec, e_x)
    y_local = np.dot(r_vec, e_y)

    # atomsk lines 958-959:
    #   P(a1) ∈ [pos, pos+|b|)  .AND.  bsign*(P(a2)-pos) ≤ 0
    mask = (x_local >= 0) & (x_local < b_mag) & (bsign * y_local <= 0)
    remove_idx = np.where(mask)[0]

    if len(remove_idx) == 0:
        logger.warning("edge_rm: no atoms in target slab.")
    else:
        stru.remove_sites(remove_idx.tolist())
        logger.info("edge_rm: removed %d atoms.", len(remove_idx))

    # atomsk line 1092: H(a1,a1) -= |b|/2
    _adjust_box(stru, e_x, -b_mag / 2.0)
    return stru


def _edge_add(stru: Structure, core_pos: np.ndarray,
              e_x: np.ndarray, e_y: np.ndarray, b_mag: float,
              bsign: float) -> Structure:
    """atomsk edge_add: clone a half-plane, then insert edge dislocation.

    Ref: atomsk opt_disloc.f90 lines 823-889 (step 0, isotropic).

    Step 0: duplicate atoms in the slab [|b|, 2|b|) along e_x,
            on the bsign*y ≥ 0 side of the slip plane.
            New atoms are shifted left by 1.25|b| along e_x.
    """
    coords = stru.cart_coords
    r_vec = coords - core_pos
    x_local = np.dot(r_vec, e_x)
    y_local = np.dot(r_vec, e_y)

    # atomsk lines 829-831:
    #   P(a1) ∈ [pos+|b|, pos+2|b|)  .AND.  bsign*(P(a2)-pos) ≥ 0
    mask = (x_local >= b_mag) & (x_local < 2 * b_mag) & (bsign * y_local >= 0)
    src_idx = np.where(mask)[0]

    if len(src_idx) == 0:
        logger.warning("edge_add: no atoms in source slab.")
    else:
        for idx in src_idx:
            r = r_vec[idx]
            # atomsk isotropic line 839:
            #   Q(new, a1) = P(i, a1) - 1.25*|b|
            r_new = r - 1.25 * b_mag * e_x
            new_coord = core_pos + r_new
            stru.append(species=stru[idx].specie, coords=new_coord,
                        coords_are_cartesian=True, validate_proximity=False)
        logger.info("edge_add: cloned %d atoms, shifted left by 1.25|b|.", len(src_idx))

    # atomsk line 916: H(a1,a1) += |b|/2
    _adjust_box(stru, e_x, b_mag / 2.0)
    return stru


# -----------------------------------------------------
# Main function
# -----------------------------------------------------

def IsotropicDislocation(params_dict: Dict[str, Any] = None) -> None:
    """Insert a straight dislocation via the isotropic Volterra displacement field."""

    params = composite_tools.format_parameters(
        basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    )

    logger.info(output_utils.SEP)
    logger.info("IsotropicDislocation started")

    try:
        input_path = Path(params["input_structure"])
        output_path = Path(params["output"])

        stru = structure_io.read_single_structure(input_path)

        dtype = params["dislocation_type"]
        if dtype not in ("screw", "edge", "edge_add", "edge_rm", "mixed"):
            raise ValueError(
                f"dislocation_type must be 'screw', 'edge', 'edge_add', "
                f"'edge_rm', or 'mixed'; got '{dtype}'"
            )

        # --- Parse direction vectors (must differ) ---
        line_str = str(params["dislocation_line"]).strip().lower()
        slip_str = str(params["slip_plane_normal"]).strip().lower()
        if line_str == slip_str:
            raise ValueError(
                f"dislocation_line and slip_plane_normal must differ, "
                f"got '{line_str}' for both."
            )
        line_dir = _parse_direction(line_str)
        slip_normal = _parse_direction(slip_str)
        line_unit, slip_unit = line_dir, slip_normal  # already unit vectors

        # --- Parse Burgers vector ---
        b_raw = params["burgers_vector"]
        is_edge_type = dtype in ("edge", "edge_add", "edge_rm")

        # Normalize to a flat list of floats (b_raw is already float/int/list
        # after parse_parameter_value — never a string at this point)
        if isinstance(b_raw, (list, tuple)):
            b_parsed = [float(x) for x in b_raw]
        else:
            b_parsed = [float(b_raw)]

        is_vector = len(b_parsed) == 3
        is_scalar = len(b_parsed) == 1

        if not is_scalar and not is_vector:
            raise ValueError(
                f"burgers_vector expects 1 number (scalar in Å) for "
                f"screw/edge/edge_add/edge_rm, or 3 numbers (bx by bz in Å) "
                f"for mixed. Got {len(b_parsed)} value(s): {b_parsed}"
            )

        # --- Consistency check: scalar ↔ non-mixed, vector ↔ mixed ---
        if is_vector and dtype != "mixed":
            raise ValueError(
                f"burgers_vector is a 3-component vector {b_parsed}, which implies "
                f"dislocation_type='mixed', but got '{dtype}'. "
                f"Hint: use a single scalar (Å) for '{dtype}'."
            )
        if is_scalar and dtype == "mixed":
            raise ValueError(
                f"burgers_vector is a scalar ({b_parsed[0]} Å), but "
                f"dislocation_type='mixed' requires a 3-component vector "
                f"(bx by bz in Å). Hint: provide 3 numbers for mixed type."
            )

        if is_scalar:
            b_mag = b_parsed[0]
            if dtype == "screw":
                burgers = b_mag * line_unit
            else:
                # edge / edge_add / edge_rm: atomsk convention — slip direction
                # = remaining positive Cartesian axis (NOT n×ξ)
                line_idx = int(np.argmax(np.abs(line_unit)))
                normal_idx = int(np.argmax(np.abs(slip_unit)))
                slip_idx = 3 - line_idx - normal_idx
                slip_dir = np.eye(3)[slip_idx]
                burgers = b_mag * slip_dir
        else:
            # Mixed: full 3D vector in Cartesian components (Å)
            burgers = np.array(b_parsed, dtype=float)

        # core_position is already a list [p1, p2] from parse_parameter_value
        core_str =  params["core_position"]
        core_pos = _parse_core_position(core_str, line_unit, stru,
                                        is_frac=params["core_frac"])

        logger.info("  Type:       %s", dtype)
        logger.info("  Burgers:    %s Å  (%.3f Å)", burgers,
                    np.linalg.norm(burgers))
        logger.info("  Line dir:   %s", line_dir)
        logger.info("  Slip norm:  %s", slip_normal)
        logger.info("  Core (cart):%s", core_pos)
        if dtype in ("edge", "edge_add", "edge_rm"):
            logger.info("  Poisson:    %.3f", params["poisson"])

        # --- Local frame for all edge types ---
        if is_edge_type:
            # atomsk convention: a1 = remaining positive Cartesian axis
            # (not n×ξ, which can give wrong sign for 4/6 axis combos)
            line_idx = int(np.argmax(np.abs(line_unit)))
            normal_idx = int(np.argmax(np.abs(slip_unit)))
            e_x_idx = 3 - line_idx - normal_idx         # remaining axis index (0+1+2=3)
            e_x = np.eye(3)[e_x_idx]                    # always positive Cartesian dir
            e_y = slip_unit                              # slip-plane normal (a2)
            b_scalar = float(np.linalg.norm(burgers))

            # bsign = sign(b·e_x), corresponds to atomsk line 614:
            #   bsign = b(a1)/DABS(b(a1))
            # b_mag is the user's scalar input (can be negative),
            # burgers = b_mag * e_x, so b·e_x = b_mag, bsign = sign(b_mag)
            bsign = 1.0 if b_mag >= 0 else -1.0

        # --- Half-plane manipulation (atomsk-compatible) ---
        if dtype == "edge_rm":
            stru = _edge_rm(stru, core_pos, e_x, e_y, b_scalar, bsign)
        elif dtype == "edge_add":
            stru = _edge_add(stru, core_pos, e_x, e_y, b_scalar, bsign)

        # --- Rigid-body shifts before elastic displacement ---
        if is_edge_type:
            _rigid_shift(stru, core_pos, e_x, e_y, b_scalar, bsign, dtype, "pre")

        # --- Apply elastic displacement ---
        stru = isotropic_dislocation_tools.apply_dislocation(
            structure=stru,
            burgers_vector=burgers,
            dislocation_line=line_dir,
            slip_plane_normal=slip_normal,
            core_position=core_pos,
            dislocation_type="edge" if is_edge_type else dtype,
            poisson=params["poisson"],
        )

        # --- Rigid-body shifts after elastic displacement ---
        if is_edge_type:
            _rigid_shift(stru, core_pos, e_x, e_y, b_scalar, bsign, dtype, "post")

        # --- Write ---
        basic_tools.ensure_directory(output_path, True)
        structure_io.write_structures(stru, output_path, True, fmt="vasp")

        logger.info("Dislocated structure written to: %s", output_path)
        logger.info("IsotropicDislocation done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("IsotropicDislocation failed", exc_info=True)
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
    IsotropicDislocation(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure dislocation_type burgers_vector", args
    )
    IsotropicDislocation(params)
