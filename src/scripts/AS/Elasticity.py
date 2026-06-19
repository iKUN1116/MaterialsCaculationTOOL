#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

# =====================================================
# Logger
# =====================================================
logger = logging.getLogger(__name__)

# =====================================================
# Default parameters
# =====================================================
DEFAULT_PARAMS = {
    "function": "AS/Elasticity",
    "input_structure": "POSCAR",
    "output": "Elasticity",
    "scales": "-0.05 0.05",   # strain range
    "num_steps": "10",        # strain steps
    "symmetry_reduce": "True" # enable symmetry reduction
}

# =====================================================
# Minimal independent strain patterns by crystal system
# Each pattern is a 3x3 matrix; the scalar strain magnitude eps is applied
# via:  strain_matrix = I + pattern * eps
# =====================================================
REDUCED_STRAIN_PATTERNS = {
    "triclinic": [  # 21 independent C_ij
        np.diag([1, 0, 0]), np.diag([0, 1, 0]), np.diag([0, 0, 1]),
        [[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0]],
        [[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]],
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    ],
    "monoclinic": [  # 13 independent C_ij
        np.diag([1, 0, 0]), np.diag([0, 1, 0]), np.diag([0, 0, 1]),
        [[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0]],
        [[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]],
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    ],
    "orthorhombic": [  # 9 independent C_ij
        np.diag([1, 0, 0]), np.diag([0, 1, 0]), np.diag([0, 0, 1]),
        [[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0]],
        [[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]],
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    ],
    "tetragonal": [  # 6 or 7 independent C_ij
        np.diag([1, 0, 0]),
        np.diag([0, 1, 0]),
        np.diag([0, 0, 1]),
        [[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0]],
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    ],
    "hexagonal": [  # 5 independent C_ij
        np.diag([1, 0, 0]),
        np.diag([0, 1, 0]),
        np.diag([0, 0, 1]),
        [[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0]],
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    ],
    "trigonal": [  # 6 or 7 independent C_ij
        np.diag([1, 0, 0]),
        np.diag([0, 1, 0]),
        np.diag([0, 0, 1]),
        [[0, 0, 0], [0, 0, 0.5], [0, 0.5, 0]],
        [[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]],
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    ],
    "cubic": [  # 3 independent C_ij
        np.diag([1, 0, 0]),
        np.diag([0, 1, 0]),
        [[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]]
    ],
}

# =====================================================
# Main Function
# =====================================================
def Elasticity(params_dict: Optional[Dict[str, Any]] = None) -> None:
    """Generate deformed structures for elastic constant calculation."""
    # ----------------------------
    # Parameter setup
    # ----------------------------
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("Elasticity started")

    try:
        input_path = Path(params["input_structure"])
        output_dir = Path(params["output"])

        # ----------------------------
        # Structure loading
        # ----------------------------
        stru = structure_io.read_single_structure(input_path)
        stru = math_tools.normalize_positions(stru)
        stru = composite_tools.rotate_to_lower_triangular(stru)

        # ----------------------------
        # Symmetry analysis
        # ----------------------------
        sga = SpacegroupAnalyzer(stru, symprec=1e-3)
        crystal_sys = sga.get_crystal_system()
        sg_symbol = sga.get_space_group_symbol()
        sg_number = sga.get_space_group_number()

        logger.info(f"Space group     : {sg_symbol} ({sg_number})")
        logger.info(f"Crystal system  : {crystal_sys.capitalize()}")
        logger.info(f"Point group     : {sga.get_point_group_symbol()}")

        # ----------------------------
        # Strain range
        # ----------------------------
        scale_min, scale_max = params["scales"]
        num_steps = int(params["num_steps"])
        symmetry_reduce = params["symmetry_reduce"]

        strain_steps = np.linspace(scale_min, scale_max, num_steps+1)
        strain_steps = strain_steps[np.abs(strain_steps) > 1e-12]

        # ----------------------------
        # Select strain pattern set
        # ----------------------------
        if symmetry_reduce:
            strain_patterns = REDUCED_STRAIN_PATTERNS.get(crystal_sys, REDUCED_STRAIN_PATTERNS["triclinic"])
            logger.info(f"Using {len(strain_patterns)} reduced strain patterns for {crystal_sys} system.")
        else:
            strain_patterns = REDUCED_STRAIN_PATTERNS["triclinic"]
            logger.info("Symmetry reduction disabled — using full triclinic 6-pattern set.")

        # ----------------------------
        # Generate deformed structures
        # ----------------------------
        total_generated = 0
        for pid, base_strain in enumerate(strain_patterns):
            for eps in strain_steps:
                strain_matrix = np.eye(3) + np.array(base_strain) * eps
                new_lattice = stru.lattice.matrix @ strain_matrix

                new_stru = Structure(
                    new_lattice,
                    [s.species for s in stru],
                    [s.frac_coords for s in stru],
                    coords_are_cartesian=False,
                )

                label = f"strain_{pid+1:02d}_{eps:+.3f}"
                subdir = output_dir / label
                basic_tools.ensure_directory(subdir, False)

                structure_io.write_structures(new_stru, str(subdir / "POSCAR"), True, "vasp", direct=True)
                np.savetxt(subdir / "strain.txt", strain_matrix - np.eye(3), fmt="% .6f")

                total_generated += 1

        # ----------------------------
        # Write reference (strain_0)
        # ----------------------------
        ref_dir = output_dir / "strain_0"
        basic_tools.ensure_directory(ref_dir, False)
        structure_io.write_structures(stru, str(ref_dir / "POSCAR"), True, "vasp", direct=True)
        np.savetxt(ref_dir / "strain.txt", np.zeros((3, 3)), fmt="% .6f")
        total_generated += 1

        logger.info(f"Total {total_generated} strained structures generated in '{output_dir}'.")
        logger.info("Elasticity done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("Elasticity failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# =====================================================
# User Interface
# =====================================================
def GenerateInputFile():
    """Generate default Elasticity input file"""
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    """Interactive execution"""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    Elasticity(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure scales num_steps", args
    )
    Elasticity(params)
