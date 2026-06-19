# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pathlib import Path

from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/ConvertCoordinatesForVasp",
    "input_structure": "POSCAR",
    "output": "POSCAR_Con",
}


# -----------------------------------------------------
# Coordinate-type detection
# -----------------------------------------------------

def _detect_coord_type(filepath: str) -> str:
    """Detect whether a POSCAR uses ``direct`` or ``cartesian`` coordinates.

    Reads the raw file, locates the coordinate-type line (after element
    counts / optional selective-dynamics), and returns ``"direct"`` or
    ``"cartesian"``.  Falls back to ``"direct"`` for non-POSCAR formats.
    """
    path = Path(filepath)

    try:
        with open(filepath) as fh:
            raw_lines = [line.strip() for line in fh if line.strip()]
    except OSError:
        return "direct"

    # Scan from line 7 (0-indexed) — after title, scale, 3 lattice vectors,
    # element names, and element counts — for the first coordinate keyword.
    for line in raw_lines[7:]:
        upper = line.upper()
        if upper.startswith("S"):
            # Selective dynamics — skip to next line
            continue
        if upper.startswith("D"):
            return "direct"
        if upper[0] in "CK":
            return "cartesian"

    return "direct"


# -----------------------------------------------------
# Main function
# -----------------------------------------------------

def ConvertCoordinatesForVasp(params_dict=None):
    """Flip coordinate format for VASP POSCAR files.

    * Fractional (Direct) → Cartesian
    * Cartesian → Fractional (Direct)
    """
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("ConvertCoordinatesForVasp started")

    try:
        input_path = params["input_structure"]
        stru = structure_io.read_single_structure(input_path)

        # Detect input coordinate type and flip
        in_type = _detect_coord_type(str(input_path))
        out_direct = in_type == "cartesian"   # Cartesian in → fractional out

        logger.info(
            "  Input  coord type: %s  →  Output: %s",
            "direct" if in_type == "direct" else "cartesian",
            "direct" if out_direct else "cartesian",
        )

        basic_tools.ensure_directory(params["output"], True)
        structure_io.write_structures(stru, params["output"], True, "vasp",
                                      direct=out_direct)

        logger.info("  Written to: %s", params["output"])
        logger.info("ConvertCoordinatesForVasp done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("ConvertCoordinatesForVasp failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


# =========================
# Interactive mode
# =========================
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    ConvertCoordinatesForVasp(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure output", args
    )
    ConvertCoordinatesForVasp(params)
