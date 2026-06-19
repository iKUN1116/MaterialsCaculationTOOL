#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, math_tools, structure_io, output_utils

# =====================================================
# Logger
# =====================================================
logger = logging.getLogger(__name__)

# =====================================================
# Constants & Defaults
# =====================================================
EV_A2_TO_J_M2 = 16.02176634  # eV/Å² → J/m²

DEFAULT_PARAMS = {
    "function": "PP/GammaSurfacePost",
    "pressure": "0.0",             # GPa
    "output": "SFE.dat",           # output file
}

# =====================================================
# Utility functions
# =====================================================
def extract_final_energy(outcar: Path) -> float | None:
    """Extract the 7th field from the last line containing '  without' in OUTCAR."""
    last_match = None
    with outcar.open("r", errors="ignore") as f:
        for line in f:
            if "  without" in line:
                last_match = line
    if not last_match:
        return None
    parts = last_match.split()
    return float(parts[6]) if len(parts) >= 7 else None

# =====================================================
# Main Function
# =====================================================
def GammaSurfacePost(params_dict: Dict[str, Any] = None) -> None:
    """Post-process stacking fault calculations and compute SFE (J/m²)."""
    # ===== Parameter loading =====
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("GammaSurfacePost started")

    try:
        pressure = float(params["pressure"])        # GPa
        normal_axis = 2
        output_path = Path(params["output"])
        prefix = "strain_"
        ref_key = "strain_0_0"
        root = Path(".")

        energies, lattices, distances = {}, {}, {}

        # ===== Data collection =====
        for d in sorted(root.glob(f"{prefix}*")):
            if not d.is_dir():
                continue

            poscar = d / "CONTCAR"
            outcar = d / "OUTCAR"
            strain_file = d / "strain.txt"

            if not (poscar.exists() and outcar.exists() and strain_file.exists()):
                logger.warning(f"Missing files in {d.name}, skipped.")
                continue

            try:
                strain_value = np.loadtxt(strain_file)
            except Exception:
                strain_value = "0.0 0.0"

            energy = extract_final_energy(outcar)
            if energy is None:
                logger.warning(f"Cannot extract energy from {outcar}")
                continue

            struct = structure_io.read_single_structure(str(poscar))
            struct = composite_tools.rotate_to_lower_triangular(struct)

            energies[d.name] = energy
            lattices[d.name] = struct.lattice.matrix
            distances[d.name] = strain_value

        if ref_key not in energies:
            raise RuntimeError(f"Reference state '{ref_key}' not found!")

        # ===== Reference value =====
        E0 = energies[ref_key]
        L0 = lattices[ref_key]
        h0 = L0[normal_axis, normal_axis]

        # ===== Calculate SFE =====
        results = {}
        for key in sorted(energies.keys()):
            dE = energies[key] - E0

            # stacking fault plane area (Å²)
            a1, a2 = lattices[key][0], lattices[key][1]
            area = np.linalg.norm(np.cross(a1, a2))
            sfe = (dE / area) * EV_A2_TO_J_M2  # J/m²

            # Pressure correction (GPa·Å → J/m²)
            h = lattices[key][normal_axis, normal_axis]
            dh = h - h0
            sfe_corr = sfe - pressure * dh * 0.1  # 0.1 = conversion factor
            results[key] = sfe_corr

        # ===== Output results =====
        basic_tools.ensure_directory(output_path.parent, True)
        with open(output_path, "w") as f:
            f.write("# strain X(Å) Y(Å) ΔE(eV) SFE(J/m²)\n")
            logger.info("strain X(Å) Y(Å) ΔE(eV) SFE(J/m²)")
            for key in sorted(energies.keys()):
                logger.info(f"{key:12s}  {distances[key][0]}  {distances[key][1]}  {dE:9.4f}  {results[key]:9.4f}")
                f.write(f"{key:12s}  {distances[key][0]}  {distances[key][1]}  {dE:12.6f}  {results[key]:12.6f}\n")

        logger.info(f"Stacking Fault Energy results saved → {output_path}")
        logger.info("GammaSurfacePost done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("GammaSurfacePost failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# =====================================================
# User Interface
# =====================================================
def GenerateInputFile():
    """Generate default input file"""
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    """Interactive execution"""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    GammaSurfacePost(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "pressure output", args
    )
    GammaSurfacePost(params)
