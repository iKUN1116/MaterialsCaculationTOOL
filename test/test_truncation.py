"""Test truncation effect on BC distance."""
import sys, warnings, time
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from pymatgen.core import Structure, Lattice
from utils import descriptor_tools as dt

stru = Structure.from_spacegroup('Pm-3m', Lattice.cubic(3.57),
    ['Ni', 'Al'], [[0, 0.5, 0.5], [0, 0, 0]])
specs = [(s.species_string, s.frac_coords) for s in stru]

print("Ni3Al 1x1x1 — truncation comparison")
print(f"  tol = {dt.DEFAULT_TOLERANCE}")
print(f"  {'rc':>5s}  {'BC(Ni,Al) full':>16s}  {'BC(Ni,Al) tr500':>18s}  {'tr500 OK?':>10s}")
print("  " + "-" * 55)

for rc in [8, 9, 10, 12, 15]:
    rc3 = 3 * rc / 4

    # without truncation
    d_Ni = dt.compute_local_descriptors('Ni', stru, specs[0][1], rc, rc3)
    d_Al = dt.compute_local_descriptors('Al', stru, specs[2][1], rc, rc3)
    bc_full = dt.environment_distance(d_Ni, d_Al)

    # with truncation
    d_Ni_t = dt.compute_local_descriptors('Ni', stru, specs[0][1], rc, rc3, truncate=500)
    d_Al_t = dt.compute_local_descriptors('Al', stru, specs[2][1], rc, rc3, truncate=500)
    bc_tr = dt.environment_distance(d_Ni_t, d_Al_t)

    # group with truncation
    groups = dt.group_by_environment(specs, stru, cutoff_2body=rc, cutoff_3body=rc3, tol=0.005, truncate=500)
    ok = "OK" if len(groups) == 2 else f"FAIL({len(groups)}g)"

    print(f"  {rc:>5.0f}  {bc_full:>16.6f}  {bc_tr:>18.6f}  {ok:>10s}")
    print(f"        full pool size: {len(d_Ni):>5d},  truncated size: {len(d_Ni_t):>5d}")
