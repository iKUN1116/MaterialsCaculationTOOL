# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

from pymatgen.core import Structure, Lattice

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

# --------------------------------------------------------
# Default parameters
# --------------------------------------------------------
DEFAULT_PARAMS = {
    "function": "AS/CrystalPerturber",
    "input_structure": "POSCAR",
    "output": "Perturbation",
    "out_num_structures": 5,
    "coord_perturb": 0.02,
    "angle_perturb": 0.02,
    "lattice_length_perturb": 0.02,
    "seed": "None",
}

# --------------------------------------------------------
# Helper functions (RNG-aware)
# --------------------------------------------------------
def _parse_range(val):
    if isinstance(val, (int, float)):
        return -val, val
    if len(val) == 1:
        return -val[0], val[0]
    return val[0], val[1]


def _perturb_fractional_coords(
    structure: Structure,
    frac_range,
    rng: np.random.Generator,
):
    low, high = _parse_range(frac_range)

    frac = np.array(structure.frac_coords)
    noise = rng.uniform(low, high, size=frac.shape)
    new_frac = (frac + noise) % 1.0

    species = [site.species for site in structure]
    return species, new_frac


def _perturb_lattice_angles(
    structure: Structure,
    frac_range,
    rng: np.random.Generator,
):
    base = np.array(structure.lattice.angles)
    low, high = _parse_range(frac_range)

    noise = rng.uniform(base * low, base * high)
    return base + noise


def _perturb_lattice_lengths(
    structure: Structure,
    frac_range,
    rng: np.random.Generator,
):
    abc = np.array(structure.lattice.abc)
    low, high = _parse_range(frac_range)

    noise = rng.uniform(abc * low, abc * high)
    return abc + noise


# --------------------------------------------------------
# Main MCT function
# --------------------------------------------------------
def CrystalPerturber(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("CrystalPerturber started")

    try:
        input_path = Path(params["input_structure"])
        output_dir = Path(params["output"])
        basic_tools.ensure_directory(output_dir, False)

        # ---- RNG initialization
        seed = params["seed"]
        rng = (
            np.random.default_rng(int(seed))
            if seed not in [None, "None"]
            else np.random.default_rng()
        )

        stru = structure_io.read_single_structure(input_path)
        n_out = int(params["out_num_structures"])

        logger.info(f"Input structure       : {input_path}")
        logger.info(f"Output directory      : {output_dir}")
        logger.info(f"Number of structures  : {n_out}")
        logger.info(f"Coordinate perturb    : ±{params['coord_perturb']}")
        logger.info(f"Angle perturb         : ±{params['angle_perturb']}")
        logger.info(f"Lattice length perturb: ±{params['lattice_length_perturb']}")
        logger.info(f"Random seed           : {seed}")

        for i in range(n_out):
            species, frac = _perturb_fractional_coords(
                stru, params["coord_perturb"], rng
            )

            angles = _perturb_lattice_angles(
                stru, params["angle_perturb"], rng
            )
            abc = _perturb_lattice_lengths(
                stru, params["lattice_length_perturb"], rng
            )

            lattice = Lattice.from_parameters(
                a=abc[0], b=abc[1], c=abc[2],
                alpha=angles[0], beta=angles[1], gamma=angles[2]
            )

            new_stru = Structure(lattice, species, frac, coords_are_cartesian=False)

            subdir = output_dir / f"{i + 1}"
            basic_tools.ensure_directory(subdir, False)
            structure_io.write_structures(new_stru, str(subdir / "POSCAR"), True, "vasp", direct=True)

        logger.info(f"Generated {n_out} perturbed structures")
        logger.info("CrystalPerturber done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("CrystalPerturber failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# --------------------------------------------------------
# User interfaces
# --------------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    CrystalPerturber(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure out_num_structures", args
    )
    CrystalPerturber(params)
