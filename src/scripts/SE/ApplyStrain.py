#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Apply a homogeneous elastic strain to the structure.

Atoms move **with** the lattice — fractional coordinates are preserved while
the cell is deformed via :math:`L_new = (I + ε) · L_old`.  This is the
standard definition of a true homogeneous strain.

For the operation that keeps Cartesian coordinates fixed (deforming only the
box, e.g. to tilt a shear plane), use ``SE/DeformCell`` instead.

The strain is specified in Voigt notation (6 components)::

    xx, yy, zz, xz, xy, yz

Shear components (*xz*, *xy*, *yz*) are interpreted as **engineering shear**
(γ = 2ε), i.e., twice the tensorial shear strain.  They are divided by 2
internally and added symmetrically to the corresponding off-diagonal elements
of the cell matrix.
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
    "function": "SE/ApplyStrain",
    "input_structure": "POSCAR",
    "strain": "0.0 0.0 0.0 0.0 0.0 0.0",  # xx yy zz xz xy yz — Voigt; off-diagonals are engineering shear
    "output": "POSCAR_strained",
}


# ----------------------------------------
# Voigt → 3×3 strain tensor
# ----------------------------------------

def voigt_to_tensor(xx: float, yy: float, zz: float,
                    xz: float, xy: float, yz: float) -> np.ndarray:
    """Convert Voigt-format strain components to a 3×3 strain tensor.

    Parameters
    ----------
    xx, yy, zz : float
        Normal strain components (ε_xx, ε_yy, ε_zz).
    xz, xy, yz : float
        Engineering shear components (γ_ij = 2·ε_ij).  They are halved
        internally to obtain the tensorial shear strains.

    Returns
    -------
    eps : (3, 3) np.ndarray
        Symmetric strain tensor ε in Cartesian coordinates.

    Notes
    -----
    Voigt mapping (user-facing order)::

        [xx, yy, zz, xz, xy, yz]  →  ε = [[ε_xx,  ε_xy,  ε_xz],
                                           [ε_xy,  ε_yy,  ε_yz],
                                           [ε_xz,  ε_yz,  ε_zz]]
    """
    e_xz = xz / 2.0
    e_xy = xy / 2.0
    e_yz = yz / 2.0

    eps = np.array([
        [xx,   e_xy, e_xz],
        [e_xy, yy,   e_yz],
        [e_xz, e_yz, zz  ],
    ])
    return eps


# ----------------------------------------
# Main function
# ----------------------------------------

def ApplyStrain(params_dict: Dict[str, Any] = None) -> None:
    """Apply a homogeneous strain — atoms move with the lattice.

    Fractional coordinates are preserved; Cartesian coordinates change
    proportionally to the strain.

    Parameters
    ----------
    params_dict : dict, optional
        Keys that override ``DEFAULT_PARAMS``.
    """
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("ApplyStrain started")

    try:
        input_path = Path(params["input_structure"])
        output_path = Path(params["output"])

        # --- Parse strain components (Voigt: xx yy zz xz xy yz) ---
        raw = params["strain"]
        if isinstance(raw, (list, tuple)):
            parts = [float(x) for x in raw]
        else:
            s = str(raw).strip()
            if s.startswith("["):
                s = s.strip("[]")
            parts = [float(x) for x in s.replace(",", " ").split()]
        if len(parts) != 6:
            raise ValueError(
                f"strain expects 6 numbers (xx yy zz xz xy yz), "
                f"got {len(parts)}: {parts}"
            )
        s_xx, s_yy, s_zz, s_xz, s_xy, s_yz = parts

        logger.info("  Voigt:  xx=%+.6f  yy=%+.6f  zz=%+.6f  xz=%+.6f  xy=%+.6f  yz=%+.6f",
                    s_xx, s_yy, s_zz, s_xz, s_xy, s_yz)
        logger.info("  (off-diagonal halved → ε_xz=%.4f  ε_xy=%.4f  ε_yz=%.4f)",
                    s_xz / 2.0, s_xy / 2.0, s_yz / 2.0)

        # --- Read structure ---
        stru = structure_io.read_single_structure(input_path)
        stru = math_tools.normalize_positions(stru)

        # --- Preserve fractional coordinates ---
        frac_coords = stru.frac_coords.copy()
        species = [site.species for site in stru]
        site_props = stru.site_properties

        # --- Build strain tensor and deform cell ---
        eps = voigt_to_tensor(s_xx, s_yy, s_zz, s_xz, s_xy, s_yz)
        F = np.eye(3) + eps
        old_lattice = stru.lattice.matrix.copy()
        new_lattice = F @ old_lattice

        logger.info("  Old lattice matrix:\n%s",
                    np.array2string(old_lattice, precision=6, suppress_small=True))
        logger.info("  New lattice matrix:\n%s",
                    np.array2string(new_lattice, precision=6, suppress_small=True))

        # --- Rebuild: deformed cell + original fractional coords ---
        new_stru = Structure(
            Lattice(new_lattice),
            species,
            frac_coords,
            coords_are_cartesian=False,
            site_properties=site_props,
        )
        new_stru = math_tools.normalize_positions(new_stru)
        new_stru.sort()

        # --- Write ---
        basic_tools.ensure_directory(output_path, True)
        structure_io.write_structures(new_stru, str(output_path), True,
                                      fmt="vasp", direct=True)

        logger.info("Strained structure written to: %s", output_path)
        logger.info("ApplyStrain done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("ApplyStrain failed", exc_info=True)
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
    ApplyStrain(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure strain", args
    )
    ApplyStrain(params)
