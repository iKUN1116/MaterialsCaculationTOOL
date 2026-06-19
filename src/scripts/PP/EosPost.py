#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import re
import logging
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any
from pymatgen.analysis.eos import EOS
from pymatgen.io.vasp import Outcar

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, structure_io, output_utils

# ----------------------------------------
# Logger
# ----------------------------------------
logger = logging.getLogger(__name__)

# ----------------------------------------
# Default parameters
# ----------------------------------------
DEFAULT_PARAMS = {
    "function": "PP/EosPost",
    "eos_type": "3",                 # Accepts number (1-7) or string
    "output": "EosResult.txt"       # Output file path
}

# ----------------------------------------
# Supported EOS Types
# ----------------------------------------
EOS_TYPES = [
    "murnaghan",
    "birch",
    "birch_murnaghan",
    "pourier_tarantola",
    "vinet",
    "deltafactor",
    "numerical_eos",
]

EV_PER_ANG3_TO_GPA = 160.21766208  # Conversion constant

def log_eos_types():
    """
    Log available Equation of State (EOS) types with descriptions,
    typical accuracy, and recommendation flags.
    """

    eos_types = [
        ("murnaghan", "Empirical EOS", "Moderate accuracy", False),
        ("birch", "2nd-order finite strain EOS", "Moderate accuracy", False),
        ("birch_murnaghan", "3rd-order Birch-Murnaghan EOS", "High accuracy (widely used)", True),
        ("poirier_tarantola", "Logarithmic strain EOS", "Good for high pressure", False),
        ("vinet", "Universal EOS (high-pressure)", "Very high accuracy", True),
        ("deltafactor", "Standardized comparison EOS", "Benchmarking purpose", False),
        ("numerical_eos", "Numerical interpolation EOS", "Depends on data quality", False),
    ]

    logger.info(f"{'EOS Type':<20}{'Description':<35}{'Accuracy':<30}{'Recommended?':<15}")
    logger.info("-" * 100)

    for name, desc, acc, recommended in eos_types:
        msg = f"{name:<20}{desc:<35}{acc:<30}{'Yes' if recommended else 'No':<15}"

        if recommended:
            logger.info(msg)
        else:
            logger.warning(msg)  # Highlight non-recommended EOS types

    logger.info(
        "Note: 'birch_murnaghan' and 'vinet' are generally recommended for DFT EOS fitting."
    )

# -----------------------------------------------------
# Main function
# -----------------------------------------------------
def EosPost(params_dict: Dict[str, Any] = None) -> None:
    """Post-process EOS data, fit curve, and output results with units."""
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("EosPost started")

    try:
        root_path = Path(".")
        pattern = re.compile(r"strain_(\d+\.\d+)")
        volumes, energies = [], []

        log_eos_types()
        logger.info(f"Working directory : {root_path.resolve()}")
        logger.info(output_utils.SEP_MINOR)

        # ===== Collect data =====
        for d in sorted(root_path.iterdir()):
            if not d.is_dir() or not pattern.fullmatch(d.name):
                continue

            poscar = d / "POSCAR"
            outcar = d / "OUTCAR"
            if not poscar.exists() or not outcar.exists():
                logger.warning(f"Missing POSCAR/OUTCAR in {d.name}, skipped.")
                continue

            stru = structure_io.read_single_structure(str(poscar))
            volume = stru.volume
            energy = Outcar(outcar).final_energy

            volumes.append(volume)
            energies.append(energy)
            logger.info(f"{d.name}: Volume={volume:.3f} Å³ | Energy={energy:.6f} eV")

        if len(volumes) < 3:
            raise ValueError("Insufficient data: at least 3 valid (V,E) points required for EOS fitting.")

        # ===== EOS type parsing =====
        eos_type_input = str(params["eos_type"]).strip().lower()
        if eos_type_input.isdigit():
            eos_index = int(eos_type_input)
            if eos_index < 1 or eos_index > len(EOS_TYPES):
                raise ValueError(f"Invalid eos_type index {eos_index}. Must be between 1 and {len(EOS_TYPES)}.")
            eos_type = EOS_TYPES[eos_index - 1]
        elif eos_type_input in EOS_TYPES:
            eos_type = eos_type_input
        else:
            raise ValueError(f"Unsupported EOS type '{eos_type_input}'. Valid options: {', '.join(EOS_TYPES)}")

        # ===== EOS fitting =====
        eos = EOS(eos_name=eos_type)
        eos_fit = eos.fit(volumes, energies)

        logger.info(output_utils.SEP_MINOR)
        logger.info(f"EOS fitting completed using model: {eos_type}")
        for k, v in eos_fit.results.items():
            logger.info(f"  {k:<20s}: {v:.6f}")

        # ===== Save results =====
        output_path = Path(params["output"])
        basic_tools.ensure_directory(output_path.parent if output_path.suffix else output_path, False)

        with open(output_path, "w") as f:
            f.write("===== EOS Fitting Results =====\n")
            f.write(f"Model: {eos_type}\n\n")
            for k, v in eos_fit.results.items():
                f.write(f"{k:<20s}: {v}\n")
            f.write("\nVolumes (Å³) and Energies (eV):\n")
            for V, E in zip(volumes, energies):
                f.write(f"{V:12.6f} {E:18.8f}\n")

        # ===== Plot EOS curve =====
        fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
        eos_fit.plot_ax(ax=ax)
        ax.set_xlabel("Volume (Å³)")
        ax.set_ylabel("Energy (eV)")
        ax.set_title(f"EOS Fit ({eos_type})")
        fig.tight_layout()

        fig_path = output_path.parent / "EOS_fit.png"
        fig.savefig(fig_path, dpi=300)
        plt.close(fig)

        logger.info(f"EOS plot saved to: {fig_path}")
        logger.info(f"Results written to: {output_path}")
        logger.info("EosPost done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("EosPost failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# -----------------------------------------------------
# User interface functions
# -----------------------------------------------------
def GenerateInputFile():
    """Generate default input file for EOS post-processing."""
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    """Interactive interface."""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    EosPost(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "eos_type output", args
    )
    EosPost(params)
