#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from utils import basic_tools, composite_tools, structure_io, output_utils

# ----------------------------------------
# Logger setup
# ----------------------------------------
logger = logging.getLogger(__name__)

# ----------------------------------------
# Default parameters
# ----------------------------------------
DEFAULT_PARAMS = {
    "function": "BF/FormatConvert",
    "input_structure": "POSCAR",
    "output": "POSCAR_newfmt",
    "output_fmt": "lammps-data",
    "input_fmt": "None",  # None means auto-detect
}

# ----------------------------------------
# ASE-supported formats logging
# ----------------------------------------
def log_ase_formats():
    """
    Log available ASE-supported formats, highlighting single-frame formats.
    """
    formats = [
        ("vasp", "POSCAR / CONTCAR", False),
        ("xyz", ".xyz", True),
        ("cif", ".cif", True),
        ("cube", ".cube", False),
        ("traj", ".traj", True),
        ("lammps-data", ".lmp", False),
        ("extxyz", ".extxyz", True),
        ("aims", ".in", False),
        ("mol", ".mol", True),
        ("vaspxml", ".xml", True),
        ("xsf", ".xsf", True),
        ("pdb", ".pdb", True),
        ("xyz_traj", ".xyz", True),
        ("cube_traj", ".cube", True),
    ]

    logger.info(f"{'Format':<15}{'Suffix':<20}{'Multi-frame?':<15}")
    logger.info("-"*50)
    for fmt, suffix, multi in formats:
        msg = f"{fmt:<15}{suffix:<20}{'Yes' if multi else 'No':<15}"
        if not multi:
            logger.warning(msg)  # Single-frame formats highlighted
        else:
            logger.info(msg)
    logger.info("Note: For multiple frames, use XyzPoscar to get every frame.")


# ----------------------------------------
# Main format conversion function
# ----------------------------------------
def FormatConvert(params_dict=None):
    """
    Convert a structure file to another format using ASE/structure_io utilities.
    """
    # Parse parameters
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("FormatConvert started")

    try:
        log_ase_formats()

        input_file = params["input_structure"]
        output_file = params["output"]
        fmt = params["output_fmt"]

        # Read structure
        logger.info(f"Reading structure from: {input_file}")
        structure = structure_io.read_structures(input_file, fmt=params["input_fmt"])

        # Write structure
        logger.info(f"Writing structure to: {output_file} (format={fmt})")
        structure_io.write_structures(structure, output_file, fmt=fmt)
        logger.info("FormatConvert done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("FormatConvert failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# ----------------------------------------
# Generate input template file
# ----------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)


# ----------------------------------------
# Interactive interface
# ----------------------------------------
def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    FormatConvert(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure output_fmt", args
    )
    FormatConvert(params)
