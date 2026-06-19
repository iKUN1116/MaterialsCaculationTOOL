#!/usr/bin/env python3
"""Test script: rotate CONTCAR around Y axis by 180 degrees, three variants."""
import sys
import numpy as np
from pathlib import Path

# Ensure we can import from src
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from utils import composite_tools, math_tools
from pymatgen.core import Structure, Lattice
from pymatgen.core.operations import SymmOp

TEST_DIR = Path(__file__).parent
INPUT_FILE = TEST_DIR / "CONTCAR"

# ============================================================
# Load and prep
# ============================================================
stru = Structure.from_file(str(INPUT_FILE))
stru = math_tools.normalize_positions(stru)

# ============================================================
# Rotation matrix: Rodrigues, Y axis, 180 degrees
# ============================================================
angle_deg = 180.0
axis = np.array([0.0, 1.0, 0.0])  # Y axis

angle_rad = np.deg2rad(angle_deg)
ux, uy, uz = axis
c = np.cos(angle_rad)
s = np.sin(angle_rad)
R = np.array([
    [c + ux*ux*(1-c),     ux*uy*(1-c) - uz*s, ux*uz*(1-c) + uy*s],
    [uy*ux*(1-c) + uz*s,  c + uy*uy*(1-c),    uy*uz*(1-c) - ux*s],
    [uz*ux*(1-c) - uy*s,  uz*uy*(1-c) + ux*s, c + uz*uz*(1-c)],
])

print("Rotation matrix R (Y axis, 180 deg):")
print(R)
print()

# ============================================================
# Variant 1: Full RotateStructure logic (with enforce_positive_basis)
# ============================================================
stru1 = composite_tools.enforce_positive_basis(stru)
new_lattice1 = stru1.lattice.matrix @ R
stru_rot1 = Structure(
    Lattice(new_lattice1),
    [site.species for site in stru1],
    stru1.frac_coords.copy(),
    coords_are_cartesian=False,
    site_properties=stru1.site_properties,
)
stru_rot1 = math_tools.normalize_positions(stru_rot1)
stru_rot1.sort()
stru_rot1 = composite_tools.enforce_positive_basis(stru_rot1)
stru_rot1.to(fmt="poscar", filename=str(TEST_DIR / "POSCAR_v1_with_enforce"))

print("Variant 1 (with enforce_positive_basis before & after) -> POSCAR_v1_with_enforce")
print("Lattice:")
print(stru_rot1.lattice.matrix)
print()

# ============================================================
# Variant 2: Without enforce_positive_basis (both calls commented)
# ============================================================
# stru2 = composite_tools.enforce_positive_basis(stru)  # COMMENTED
stru2 = stru  # use raw structure directly
new_lattice2 = stru2.lattice.matrix @ R
stru_rot2 = Structure(
    Lattice(new_lattice2),
    [site.species for site in stru2],
    stru2.frac_coords.copy(),
    coords_are_cartesian=False,
    site_properties=stru2.site_properties,
)
stru_rot2 = math_tools.normalize_positions(stru_rot2)
stru_rot2.sort()
# stru_rot2 = composite_tools.enforce_positive_basis(stru_rot2)  # COMMENTED
stru_rot2.to(fmt="poscar", filename=str(TEST_DIR / "POSCAR_v2_no_enforce"))

print("Variant 2 (enforce_positive_basis COMMENTED) -> POSCAR_v2_no_enforce")
print("Lattice:")
print(stru_rot2.lattice.matrix)
print()

# ============================================================
# Variant 3: Directly use SymmOp.from_rotation_and_translation(R)
# ============================================================
stru3 = stru.copy()  # raw structure, no pre-processing
rot_op = SymmOp.from_rotation_and_translation(R)
stru_rot3 = stru3.copy()
stru_rot3.apply_operation(rot_op)
stru_rot3 = math_tools.normalize_positions(stru_rot3)
stru_rot3.sort()
stru_rot3.to(fmt="poscar", filename=str(TEST_DIR / "POSCAR_v3_SymmOp"))

print("Variant 3 (SymmOp.from_rotation_and_translation) -> POSCAR_v3_SymmOp")
print("Lattice:")
print(stru_rot3.lattice.matrix)
print()

print("Done. Output files in test/:")
print("  POSCAR_v1_with_enforce")
print("  POSCAR_v2_no_enforce")
print("  POSCAR_v3_SymmOp")
