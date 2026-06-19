#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from pymatgen.io.vasp import Vasprun
from pymatgen.analysis.elasticity.elastic import ElasticTensor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, structure_io, output_utils

# =====================================================
# Logger
# =====================================================
logger = logging.getLogger(__name__)

# =====================================================
# Default parameters
# =====================================================
DEFAULT_PARAMS = {
    "function": "PP/ElasticPost",
    "output": "ElasticResults.txt"  # output file path
}

# =====================================================
# Symmetrization helpers
# =====================================================
def symmetrize_cubic(C):
    """Enforce cubic symmetry on C_ij matrix.

    Elasticity.py reduced set for cubic: ε_xx, ε_yy, γ_xy.
    (ε_zz, γ_yz, γ_xz are redundant because C11=C22=C33, C44=C55=C66.)

    C12 is obtained from C[1,0] (= S_yy / ε_xx), which is always
    well-determined. C[0,1] (= S_xx / ε_yy) is also well-determined
    when the ε_yy pattern is present, but for robustness against
    legacy strain directories we use the ε_xx-derived element.
    """
    C_new = np.zeros((6, 6))
    C11 = C[0, 0]
    C12 = C[1, 0]          # S_yy / ε_xx — robust for all pattern sets
    C44 = C[5, 5]          # S_xy / γ_xy
    C_new[0, 0] = C_new[1, 1] = C_new[2, 2] = C11
    C_new[0, 1] = C_new[0, 2] = C_new[1, 0] = C_new[1, 2] = C_new[2, 0] = C_new[2, 1] = C12
    C_new[3, 3] = C_new[4, 4] = C_new[5, 5] = C44
    return C_new

def symmetrize_hexagonal(C):
    """Enforce hexagonal symmetry on C_ij matrix.

    Elasticity.py reduced set for hexagonal: ε_xx, ε_yy, ε_zz, γ_yz, γ_xy.
    (γ_xz is redundant because C44=C55.)

    C12 is taken from C[1,0] (= S_yy / ε_xx), which is always
    well-determined regardless of whether ε_yy was included in the
    strain set. C13 averages only the three well-determined
    off-diagonal normal elements C[0,2], C[1,2], C[2,0].
    """
    C_new = np.zeros((6, 6))
    C11 = C[0, 0]
    C12 = C[1, 0]
    C13 = (C[0, 2] + C[1, 2] + C[2, 0]) / 3.0
    C33 = C[2, 2]
    C44 = C[3, 3]
    C66 = (C11 - C12) / 2.0
    C_new[0, 0] = C_new[1, 1] = C11
    C_new[0, 1] = C_new[1, 0] = C12
    C_new[0, 2] = C_new[1, 2] = C_new[2, 0] = C_new[2, 1] = C13
    C_new[2, 2] = C33
    C_new[3, 3] = C_new[4, 4] = C44
    C_new[5, 5] = C66
    return C_new

def symmetrize_tetragonal(C):
    """Enforce tetragonal symmetry on C_ij matrix.

    Elasticity.py reduced set for tetragonal: ε_xx, ε_yy, ε_zz, γ_yz, γ_xy.
    C66 is independent in tetragonal — taken directly from C[5,5].
    """
    C_new = np.zeros((6, 6))
    C11 = C[0, 0]
    C12 = C[1, 0]
    C13 = (C[0, 2] + C[1, 2] + C[2, 0]) / 3.0
    C33 = C[2, 2]
    C44 = C[3, 3]
    C66 = C[5, 5]
    C_new[0, 0] = C_new[1, 1] = C11
    C_new[0, 1] = C_new[1, 0] = C12
    C_new[0, 2] = C_new[1, 2] = C_new[2, 0] = C_new[2, 1] = C13
    C_new[2, 2] = C33
    C_new[3, 3] = C_new[4, 4] = C44
    C_new[5, 5] = C66
    return C_new

def symmetrize_trigonal(C):
    """Enforce trigonal (Laue class 3m) symmetry on C_ij matrix.

    Elasticity.py reduced set for trigonal: ε_xx, ε_yy, ε_zz, γ_yz, γ_xz, γ_xy.
    All 6 Voigt columns are directly excited, so the design matrix is
    fully well-conditioned. We still use single-source extraction for
    robustness against legacy strain directories that may omit ε_yy or γ_yz.
    """
    C_new = np.zeros((6, 6))
    C11 = (C[0, 0] + C[1, 1]) / 2.0
    C12 = C[1, 0]                                # S_yy / ε_xx (robust)
    C13 = (C[0, 2] + C[1, 2] + C[2, 0]) / 3.0
    C33 = C[2, 2]
    C44 = C[4, 4]                                 # C55 from γ_xz (robust)
    C14 = C[3, 0]                                 # S_yz / ε_xx (robust)
    C66 = (C11 - C12) / 2.0

    C_new[0, 0] = C_new[1, 1] = C11
    C_new[0, 1] = C_new[1, 0] = C12
    C_new[0, 2] = C_new[1, 2] = C_new[2, 0] = C_new[2, 1] = C13
    C_new[2, 2] = C33
    C_new[3, 3] = C_new[4, 4] = C44
    C_new[5, 5] = C66
    C_new[0, 3] = C_new[3, 0] = C14
    C_new[1, 3] = C_new[3, 1] = -C14
    C_new[4, 5] = C_new[5, 4] = C14
    return C_new


def enforce_voigt_symmetry(C):
    """Enforce Voigt symmetry: C_ij = C_ji.

    The stiffness tensor must be symmetric (Maxwell relation / strain
    energy potential). Since each row of C is fitted independently by
    least-squares, the raw result may be slightly asymmetric due to
    numerical noise. This also serves as the correct "symmetrization"
    for triclinic crystals (21 independent constants, no crystal
    symmetry beyond Voigt).
    """
    return 0.5 * (C + C.T)


def symmetrize_orthorhombic(C):
    """Enforce orthorhombic symmetry on C_ij matrix.

    Orthorhombic: 9 independent constants (C11, C22, C33, C12, C13, C23,
    C44, C55, C66 — all independent, no equality relations).
    Elasticity.py uses the full 6-pattern set, so all columns are
    well-conditioned and averaging of symmetric pairs is safe.
    """
    C_new = np.zeros((6, 6))
    C11 = C[0, 0]
    C22 = C[1, 1]
    C33 = C[2, 2]
    C12 = (C[0, 1] + C[1, 0]) / 2.0
    C13 = (C[0, 2] + C[2, 0]) / 2.0
    C23 = (C[1, 2] + C[2, 1]) / 2.0
    C44 = C[3, 3]
    C55 = C[4, 4]
    C66 = C[5, 5]

    C_new[0, 0] = C11
    C_new[1, 1] = C22
    C_new[2, 2] = C33
    C_new[0, 1] = C_new[1, 0] = C12
    C_new[0, 2] = C_new[2, 0] = C13
    C_new[1, 2] = C_new[2, 1] = C23
    C_new[3, 3] = C44
    C_new[4, 4] = C55
    C_new[5, 5] = C66
    # All other elements remain zero (symmetry-forbidden)
    return C_new


def symmetrize_monoclinic(C):
    """Enforce monoclinic symmetry on C_ij matrix.

    Monoclinic (Laue class 2/m): 13 independent constants.
    Standard setting with unique axis b (2-fold || y, mirror ⟂ y).

    Symmetry-forbidden elements (set to zero):
        C14, C16, C24, C26, C34, C36, C45, C56
        (and their Voigt-symmetric counterparts).

    Elasticity.py uses the full 6-pattern set for monoclinic,
    so all Voigt columns are well-conditioned.
    """
    C_new = np.zeros((6, 6))
    C11 = C[0, 0]
    C22 = C[1, 1]
    C33 = C[2, 2]
    C44 = C[3, 3]
    C55 = C[4, 4]
    C66 = C[5, 5]
    C12 = (C[0, 1] + C[1, 0]) / 2.0
    C13 = (C[0, 2] + C[2, 0]) / 2.0
    C23 = (C[1, 2] + C[2, 1]) / 2.0
    C15 = (C[0, 4] + C[4, 0]) / 2.0
    C25 = (C[1, 4] + C[4, 1]) / 2.0
    C35 = (C[2, 4] + C[4, 2]) / 2.0
    C46 = (C[3, 5] + C[5, 3]) / 2.0

    C_new[0, 0] = C11
    C_new[1, 1] = C22
    C_new[2, 2] = C33
    C_new[3, 3] = C44
    C_new[4, 4] = C55
    C_new[5, 5] = C66
    C_new[0, 1] = C_new[1, 0] = C12
    C_new[0, 2] = C_new[2, 0] = C13
    C_new[1, 2] = C_new[2, 1] = C23
    C_new[0, 4] = C_new[4, 0] = C15
    C_new[1, 4] = C_new[4, 1] = C25
    C_new[2, 4] = C_new[4, 2] = C35
    C_new[3, 5] = C_new[5, 3] = C46
    # All other elements remain zero (symmetry-forbidden)
    return C_new


# =====================================================
# Main function
# =====================================================
def ElasticPost(params_dict: Optional[Dict[str, Any]] = None):
    """Post-process elasticity results and compute C_ij matrix."""
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("ElasticPost started")

    try:
        root = Path(".")
        strain_prefix = "strain_"
        tol = float(1e-6)
        output_file = Path(params["output"])

        basic_tools.ensure_directory(output_file, True)

        # ---- helper: 3x3 → Voigt vector (engineering shear) ----
        def to_voigt(tensor3x3):
            return np.array([
                tensor3x3[0, 0],
                tensor3x3[1, 1],
                tensor3x3[2, 2],
                tensor3x3[1, 2] + tensor3x3[2, 1],   # 2 * E_yz
                tensor3x3[0, 2] + tensor3x3[2, 0],   # 2 * E_xz
                tensor3x3[0, 1] + tensor3x3[1, 0],   # 2 * E_xy
            ])

        # ---- collect data: Green-Lagrange strain + 2nd PK stress ----
        E_list, S_list = [], []
        zero_stresses_vasp = []

        for d in sorted(root.iterdir()):
            if not d.is_dir() or not d.name.startswith(strain_prefix):
                continue
            strain_file = d / "strain.txt"
            vasprun_file = d / "vasprun.xml"
            if not strain_file.exists() or not vasprun_file.exists():
                logger.warning(f"Skipping {d.name}: missing required files.")
                continue

            H = np.loadtxt(strain_file)               # displacement gradient: F - I
            sigma_vasp = Vasprun(vasprun_file,
                                 parse_potcar_file=False).ionic_steps[-1]["stress"]

            if np.allclose(H, 0, atol=tol):
                zero_stresses_vasp.append(sigma_vasp)
                continue

            # Green-Lagrange strain:  E = (FᵀF - I) / 2
            F = H + np.eye(3)
            E_green = 0.5 * (F.T @ F - np.eye(3))

            # Cauchy stress (true sign):  σ_true = -σ_vasp   [kBar]
            sigma_true = -sigma_vasp

            # 2nd Piola-Kirchhoff stress:  S = J · F⁻¹ · σ · F⁻ᵀ
            J = np.linalg.det(F)
            F_inv = np.linalg.inv(F)
            S_pk2 = J * F_inv @ sigma_true @ F_inv.T

            E_list.append(to_voigt(E_green))
            S_list.append(to_voigt(S_pk2))

        if not E_list:
            logger.error("No valid strain/stress data found!")
            raise RuntimeError("No valid strain/stress data found!")

        # equilibrium stress correction
        if zero_stresses_vasp:
            eq_sigma = np.mean([-s for s in zero_stresses_vasp], axis=0)
        else:
            eq_sigma = np.zeros((3, 3))
        logger.info(f"Equilibrium Cauchy stress:\n{eq_sigma}")
        logger.info("Applied equilibrium stress correction to all PK2 stresses.")

        for i in range(len(S_list)):
            S_list[i] -= to_voigt(eq_sigma)

        # ---- multivariate least-squares fit:  S = C · E  ----
        E_mat = np.array(E_list)   # (N, 6)
        S_mat = np.array(S_list)   # (N, 6)

        # Solve  S = E @ Cᵀ  →  Cᵀ = lstsq(E, S)  →  C = Cᵀᵀ
        result = np.linalg.lstsq(E_mat, S_mat, rcond=None)
        C = result[0].T
        if len(result[1]) > 0:
            logger.info(f"Fit residuals: {result[1]}")

        # kBar → GPa  (no sign flip — already converted to true stress convention)
        C *= 0.1

        # ---- Symmetry enforcement ----
        ref_poscar = root / "strain_0" / "POSCAR"
        if ref_poscar.exists():
            stru = structure_io.read_single_structure(str(ref_poscar))
            sga = SpacegroupAnalyzer(stru, symprec=1e-3)
            crystal_sys = sga.get_crystal_system()
            logger.info(f"Detected crystal system: {crystal_sys.capitalize()}")

            # Step 1: crystal-specific symmetrization (selects well-determined elements)
            if crystal_sys == "cubic":
                C = symmetrize_cubic(C)
            elif crystal_sys == "hexagonal":
                C = symmetrize_hexagonal(C)
            elif crystal_sys == "tetragonal":
                C = symmetrize_tetragonal(C)
            elif crystal_sys == "trigonal":
                C = symmetrize_trigonal(C)
            elif crystal_sys == "orthorhombic":
                C = symmetrize_orthorhombic(C)
            elif crystal_sys == "monoclinic":
                C = symmetrize_monoclinic(C)
            elif crystal_sys == "triclinic":
                logger.info("Triclinic: only Voigt symmetry applied "
                            "(21 independent constants).")

            # Step 2: enforce Voigt symmetry C_ij = C_ji
            # (clean-up for triclinic; no-op for matrices already fully symmetrized)
            C = enforce_voigt_symmetry(C)
        else:
            C = enforce_voigt_symmetry(C)
            logger.warning("strain_0/POSCAR not found — only Voigt symmetry enforced.")
            crystal_sys = "unknown"

        # ---- Save and print Cij ----
        np.savetxt(output_file, C, fmt="%12.6f")
        logger.info(f"\nElastic constants (Cij) [GPa]:\n{np.array2string(C, formatter={'float_kind':lambda x: f'{x:8.2f}'})}")
        logger.info(f"\nCij matrix saved to: {output_file}")

        # ---- Compute macroscopic moduli ----
        elastic_tensor = ElasticTensor.from_voigt(C)
        logger.info("Elastic properties summary (GPa):")
        logger.info(f"Bulk modulus (VRH) : {elastic_tensor.k_vrh:.3f}")
        logger.info(f"Shear modulus (VRH): {elastic_tensor.g_vrh:.3f}")
        logger.info(f"Young's modulus    : {elastic_tensor.y_mod/1e9:.3f}")
        logger.info(f"Universal anisotropy: {elastic_tensor.universal_anisotropy:.3f}")
        logger.info("ElasticPost done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("ElasticPost failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# =====================================================
# User Interface
# =====================================================
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    ElasticPost(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "output", args
    )
    ElasticPost(params)
