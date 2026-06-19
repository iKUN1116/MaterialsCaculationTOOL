# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import itertools
import textwrap
import numpy as np
import logging
from pathlib import Path
from pymatgen.core.surface import SlabGenerator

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
    "function": "SE/Surface",
    "input_structure": "POSCAR",
    "miller_index": "0 0 1",
    "min_slab_size": 10,
    "min_vacuum_size": 0.0,
    "lll_reduce": "True",
    "primitive": "False",
    "get_orthogonal_c": "False",
    "center_slab": "False",
    "max_normal_search": 5,
    "u_v": "1 0 0 0 1 0",  # Optional: [u1,u2,u3,v1,v2,v3]
    "output": "POSCAR_slab",
}

# ============================================================
# Main Surface Generation Function
# ============================================================
def Surface(params_dict=None):
    """
    Generate a surface slab from a bulk structure.
    Supports optional in-plane vector adjustment (u,v) and
    orthogonal c-axis enforcement.
    """
    try:
        # -----------------------------
        # 1. Load parameters
        # -----------------------------
        params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
        params = composite_tools.format_parameters(params)

        logger.info(output_utils.SEP)
        logger.info("Surface generation started")

        # -----------------------------
        # 2. Read and normalize bulk structure
        # -----------------------------
        bulk = structure_io.read_single_structure(params["input_structure"])
        bulk = math_tools.normalize_positions(bulk)

        # max_normal_search as None if 0, or disabled when get_orthogonal_c is True
        max_normal_search = None if params["max_normal_search"] == 0 else params["max_normal_search"]
        if params["get_orthogonal_c"]:
            if max_normal_search is not None:
                msg = (
                    f"get_orthogonal_c is enabled; max_normal_search "
                    f"(value={max_normal_search}) will be automatically "
                    f"disabled because it would break the Z-direction "
                    f"symmetry required by get_orthogonal_c."
                )
                logger.warning(textwrap.fill(msg, width=58))
            max_normal_search = None

        # -----------------------------
        # 3. Generate initial slab
        # -----------------------------
        slab_gen = SlabGenerator(
            initial_structure=bulk,
            miller_index=params["miller_index"],
            min_slab_size=float(params["min_slab_size"]),
            min_vacuum_size=float(params["min_vacuum_size"]),
            center_slab=params["center_slab"],
            lll_reduce=bool(params["lll_reduce"]),
            primitive=bool(params["primitive"]),
            max_normal_search=max_normal_search,
            reorient_lattice=True,
        )

        slab = slab_gen.get_slab()
        logger.info(f"Slab atoms: {len(slab)}")

        # -----------------------------
        # 4. Optional: apply user-specified in-plane vectors
        # -----------------------------
        if len(params["u_v"]) != 6:
            raise ValueError("u_v must be a list of 6 numbers: [u1,u2,u3,v1,v2,v3]")
        if params["u_v"] != [1,0,0,0,1,0]:
            # Extract u and v vectors
            u = np.array(params["u_v"][:3], dtype=float)
            v = np.array(params["u_v"][3:], dtype=float)
            # Make supercell with given in-plane vectors, c along z
            slab.make_supercell([[u[0], u[1], u[2]], [v[0], v[1], v[2]], [0, 0, 1]])
            logger.info("Applied custom in-plane vectors")
            logger.info("  u= %2.0f %2.0f %2.0f", u[0], u[1], u[2])
            logger.info("  v= %2.0f %2.0f %2.0f", v[0], v[1], v[2])

        # -----------------------------
        # 5. Optional: enforce c perpendicular to surface
        # -----------------------------
        if params["get_orthogonal_c"]:
            slab = slab.get_orthogonal_c_slab()
            logger.info("Applied c-axis orthogonalization")

        # -----------------------------
        # 6. Rotate lattice to lower-triangular
        # -----------------------------
        slab = composite_tools.rotate_to_lower_triangular(slab)

        # -----------------------------
        # 7. Sort atoms and write output
        # -----------------------------
        slab.sort()
        output_path = Path(params["output"])
        basic_tools.ensure_directory(output_path, True)
        structure_io.write_structures(slab, str(output_path), True, "vasp", direct=True)
        logger.info(f"Surface written to: {output_path}")
        logger.info("Surface generation done")
        logger.info(output_utils.SEP)

    except Exception:
        logger.error("Surface generation failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# ============================================================
# User Interfaces
# ============================================================
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    Surface(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure miller_index min_slab_size", args
    )
    Surface(params)
