#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Modify the periodic cell matrix by directly adding values to its components
while keeping atomic Cartesian coordinates fixed.

The six values are **added directly** to the cell matrix (units: Å)::

    xx → cell[0,0]     yy → cell[1,1]     zz → cell[2,2]
    xz → cell[2,0]     xy → cell[1,0]     yz → cell[2,1]

Off-diagonal values go to the **lower triangle** only (no halving, no
symmetric distribution).  This avoids artefacts when the cell is not in
a standard orthogonal form.

This is NOT a homogeneous strain (which would preserve fractional
coordinates).  Instead the box is deformed around the atoms — atoms stay
at their original Cartesian positions.  Useful for, e.g., tilting the box
to accommodate a shear plane or adjusting boundary conditions for
dislocation / interface models.

For true homogeneous strain, use ``SE/ApplyStrain``.
"""

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

from pymatgen.core import Structure, Lattice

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
    "function": "SE/DeformCell",
    "input_structure": "POSCAR",
    "deformation": "0.0 0.0 0.0 0.0 0.0 0.0",  # xx yy zz xz xy yz (Å) — added directly to cell matrix
    "output": "POSCAR_deformed",
}


# ----------------------------------------
# Main function
# ----------------------------------------

def DeformCell(params_dict: Dict[str, Any] = None) -> None:
    """Deform the periodic cell box, keeping Cartesian coords fixed.

    Parameters
    ----------
    params_dict : dict, optional
        Keys that override ``DEFAULT_PARAMS``.
    """
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("DeformCell started")

    try:
        input_path = Path(params["input_structure"])
        output_path = Path(params["output"])

        # --- Parse deformation components (Voigt: xx yy zz xz xy yz) ---
        raw = params["deformation"]

        parts = [float(x) for x in raw]

        if len(parts) != 6:
            raise ValueError(
                f"deformation expects 6 numbers (xx yy zz xz xy yz), "
                f"got {len(parts)}: {parts}"
            )
        d_xx, d_yy, d_zz, d_xz, d_xy, d_yz = parts

        logger.info("  Add to cell (Å):  xx=%+.6f  yy=%+.6f  zz=%+.6f  "
                    "xz=%+.6f  xy=%+.6f  yz=%+.6f",
                    d_xx, d_yy, d_zz, d_xz, d_xy, d_yz)
        logger.info("  (off-diagonal → lower triangle: xz→cell[2,0]  xy→cell[1,0]  yz→cell[2,1])")

        # --- Read structure ---
        stru = structure_io.read_single_structure(input_path)
        stru = math_tools.normalize_positions(stru)

        # --- Preserve Cartesian coordinates ---
        cart_coords = stru.cart_coords.copy()
        species = [site.species for site in stru]
        site_props = stru.site_properties

        # --- Directly modify cell matrix components ---
        old_lattice = stru.lattice.matrix.copy()
        new_lattice = old_lattice.copy()

        # Diagonal: add directly (Å)
        new_lattice[0, 0] += d_xx
        new_lattice[1, 1] += d_yy
        new_lattice[2, 2] += d_zz

        # Off-diagonal → lower triangle (no halving, no symmetric distribute)
        new_lattice[2, 0] += d_xz   # xz → lower triangle (zx position)
        new_lattice[1, 0] += d_xy   # xy → lower triangle (yx position)
        new_lattice[2, 1] += d_yz   # yz → lower triangle (zy position)

        logger.info("  Old lattice matrix:\n%s",
                    np.array2string(old_lattice, precision=6, suppress_small=True))
        logger.info("  New lattice matrix:\n%s",
                    np.array2string(new_lattice, precision=6, suppress_small=True))

        # --- Rebuild structure: deformed cell + original Cartesian coords ---
        # NOTE: we intentionally do NOT call normalize_positions here — wrapping
        # fractional coordinates would change Cartesian positions and break the
        # Cartesian-coordinate preservation guarantee.
        new_stru = Structure(
            Lattice(new_lattice),
            species,
            cart_coords,
            coords_are_cartesian=True,
            site_properties=site_props,
        )
        new_stru.sort()

        # --- Write ---
        basic_tools.ensure_directory(output_path, True)
        structure_io.write_structures(new_stru, str(output_path), True,
                                      fmt="vasp", direct=True)

        logger.info("Deformed structure written to: %s", output_path)
        logger.info("DeformCell done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("DeformCell failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# ----------------------------------------
# User interface
# ----------------------------------------

def GenerateInputFile():
    """Append default parameter section to input.in."""
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    """Prompt user for parameters and run."""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    DeformCell(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure deformation", args
    )
    DeformCell(params)
