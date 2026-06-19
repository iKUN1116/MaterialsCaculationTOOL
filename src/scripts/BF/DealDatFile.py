# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from utils import basic_tools, composite_tools, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/DealDatFile",
    "input_structure": "data.dat",
    "output":"figures"
}

def DealDatFile(params_dict = None):
    params = basic_tools.merge_default_parameters(params_dict,DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("DealDatFile started")

    try:
        dat_file = params["input_structure"]
        out_dir = Path(params["output"])
        basic_tools.ensure_directory(out_dir, False)
        with open(dat_file, "r") as f:
            first_line = f.readline().strip()

        has_header = False
        labels = None

        try:
            [float(x) for x in first_line.split()]
        except ValueError:
            has_header = True
            labels = first_line.split()

        if has_header:
            data = np.loadtxt(dat_file, skiprows=1)
        else:
            data = np.loadtxt(dat_file)

        x = data[:, 0]
        ncols = data.shape[1]

        for i in range(1, ncols):
            y = data[:, i]

            plt.figure(figsize=(5, 4))
            plt.plot(x, y, "o-", linewidth=1.8)

            # Axis labels
            if has_header:
               plt.xlabel(labels[0])
               plt.ylabel(labels[i] if i < len(labels) else "")
            else:
               plt.xlabel("")
               plt.ylabel("")

            plt.tight_layout()

            #  Column 2 → 1.png, column 3 → 2.png
            fig_name = out_dir / f"{i}.png"
            plt.savefig(fig_name, dpi=300)
            plt.close()

            logger.info(f"Saved: {fig_name}")

        logger.info("DealDatFile done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("DealDatFile failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    DealDatFile(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure output", args
    )
    DealDatFile(params)
