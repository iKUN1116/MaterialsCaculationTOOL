# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
from pathlib import Path

from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/XyzPoscar",
    "input_structure": "XDATCAR",
    "step": "1",
    "output": "figures",
}

# ============================================================
# Main Function
# ============================================================
def XyzPoscar(params_dict=None):

    # -------- Parameter parsing --------
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("XyzPoscar started")

    try:
        input_file = params["input_structure"]
        step = int(params["step"])
        output_dir = Path(params["output"])

        if step <= 0:
            raise ValueError("Parameter 'step' must be a positive integer.")

        # -------- Read structures --------
        stru_list = structure_io.read_structures(input_file, to_pymatgen=True)
        n_struct = len(stru_list)

        logger.info(f"Detected {n_struct} structures.")

        if n_struct == 0:
            logger.info("No structures found. Exit.")
            logger.info("XyzPoscar done")
            logger.info(output_utils.SEP)
            return

        # -------- Write POSCAR files --------
        for i in range(0, n_struct, step):
            stru = stru_list[i]
            stru.sort()
            stru = composite_tools.rotate_to_lower_triangular(stru)

            # Create subdirectory
            poscar_dir = output_dir / f"strain_{i:04d}"
            basic_tools.ensure_directory(poscar_dir, False)

            poscar_path = poscar_dir / "POSCAR"
            structure_io.write_structures(stru, str(poscar_path), True, "vasp", direct=True)

        logger.info("All structures exported successfully.")
        logger.info("XyzPoscar done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("XyzPoscar failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    XyzPoscar(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure step", args
    )
    XyzPoscar(params)
