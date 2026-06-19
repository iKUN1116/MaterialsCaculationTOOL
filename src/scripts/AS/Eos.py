# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import numpy as np
from pathlib import Path
import sys, logging
from typing import Dict, Any
sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "AS/Eos",
    "input_structure": "POSCAR",
    "output": "EOS",
    "scales": "0.94 1.06",      # Start/end scale factors
    "scales_steps": 10          # Number of scale steps
}

# -------------------------------------------------------
# Main function
# -------------------------------------------------------
def Eos(params_dict: Dict[str, Any] = None) -> None:
    """Generate structure sequences at different volume scales for EOS fitting."""
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("Eos started")

    try:
        # Read structure file
        stru = structure_io.read_single_structure(params["input_structure"])
        v0 = stru.volume
        # Scale range and number of steps
        if len(params["scales"]) != 2:
            raise ValueError("'scales' must have two values, such as '0.94 1.06'")
        scale_min, scale_max = params["scales"]
        n_steps = int(params["scales_steps"])
        scales = np.linspace(scale_min, scale_max, n_steps+1)
        output_dir = Path(params["output"])

        logger.info(f"Running EOS generation: {n_steps} steps from {scale_min} → {scale_max}")
        logger.info(f"Initial volume: {v0:.3f} Å³")

        for s in scales:
            new_stru = stru.copy()
            new_stru.scale_lattice(v0 * s)

            subdir = output_dir / f"strain_{s:.3f}"
            basic_tools.ensure_directory(subdir, False)

            structure_io.write_structures(new_stru, str(subdir / "POSCAR"), True, "vasp", direct=True)

        logger.info(f"EOS generation complete!")
        logger.info("Eos done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("Eos failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -------------------------------------------------------
# User interface functions
# -------------------------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    Eos(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure scales scales_steps", args
    )
    Eos(params)
