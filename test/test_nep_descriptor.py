"""Test NEP-style descriptor: cutoff sweep on Ni3Al + BCC W."""
import sys, warnings, time
warnings.filterwarnings('ignore')
sys.path.insert(0, '.')

from pymatgen.core import Structure, Lattice
from utils import descriptor_tools as dt

# ---- Ni3Al 1×1×1 — cutoff sweep ----------------------------------
stru = Structure.from_spacegroup('Pm-3m', Lattice.cubic(3.57),
    ['Ni', 'Al'], [[0, 0.5, 0.5], [0, 0, 0]])
specs = [(s.species_string, s.frac_coords) for s in stru]

print("Ni3Al 1x1x1 — cutoff sweep")
print(f"{'rc':>6s}  {'BC(Ni,Ni)':>14s}  {'BC(Ni,Al)':>14s}  {'ratio':>12s}  {'groups':>8s}")
print("-" * 60)
for rc in [6, 8, 9, 10, 12, 15, 18, 20, 25]:
    t0 = time.time()
    rc3 = 3 * rc / 4
    d0 = dt.compute_local_descriptors('Ni', stru, specs[0][1], rc, rc3)
    d1 = dt.compute_local_descriptors('Ni', stru, specs[1][1], rc, rc3)
    d2 = dt.compute_local_descriptors('Al', stru, specs[2][1], rc, rc3)
    bc_eq = dt.environment_distance(d0, d1)
    bc_neq = dt.environment_distance(d0, d2)
    r = bc_neq / max(bc_eq, 1e-20)
    groups = dt.group_by_environment(specs, stru, cutoff_2body=rc, cutoff_3body=rc3, tol=0.005)
    dt_ms = (time.time() - t0) * 1000
    ok = "OK" if len(groups) == 2 else f"FAIL({len(groups)}g)"
    print(f"{rc:>6.0f}  {bc_eq:>14.4e}  {bc_neq:>14.6f}  {r:>12.1f}x  {ok:>8s}  ({dt_ms:.0f}ms)")

# ---- BCC W 2×2×2 — cutoff sweep ----------------------------------
print()
stru_w = Structure.from_spacegroup('Im-3m', Lattice.cubic(3.165), ['W'], [[0, 0, 0]])
stru_w.make_supercell([2, 2, 2])
specs_w = [(s.species_string, s.frac_coords) for s in stru_w]
print(f"BCC W 2x2x2 ({len(stru_w)} atoms) — cutoff sweep")
print(f"{'rc':>6s}  {'BC(W,W)':>14s}  {'groups':>8s}  {'ms':>8s}")
print("-" * 40)
for rc in [6, 8, 9, 10, 12, 15, 18, 20, 25]:
    t0 = time.time()
    rc3 = 3 * rc / 4
    d0 = dt.compute_local_descriptors('W', stru_w, specs_w[0][1], rc, rc3)
    d1 = dt.compute_local_descriptors('W', stru_w, specs_w[1][1], rc, rc3)
    bc = dt.environment_distance(d0, d1)
    groups = dt.group_by_environment(specs_w, stru_w, cutoff_2body=rc, cutoff_3body=rc3, tol=0.005)
    dt_ms = (time.time() - t0) * 1000
    ok = "OK" if len(groups) == 1 else f"FAIL({len(groups)}g)"
    print(f"{rc:>6.0f}  {bc:>14.4e}  {len(groups):>8d}  {dt_ms:>6.0f}ms  {ok}")

# ---- Ni3Al 3×3×3 — 1-cutoff test ---------------------------------
print()
stru_big = Structure.from_spacegroup('Pm-3m', Lattice.cubic(3.57),
    ['Ni', 'Al'], [[0, 0.5, 0.5], [0, 0, 0]])
stru_big.make_supercell([3, 3, 3])
specs_big = [(s.species_string, s.frac_coords) for s in stru_big]
n_ni = sum(1 for s in stru_big if s.species_string == 'Ni')
n_al = sum(1 for s in stru_big if s.species_string == 'Al')
print(f"Ni3Al 3x3x3 ({len(stru_big)} atoms: {n_ni}Ni+{n_al}Al) — cutoff=12")
t0 = time.time()
groups = dt.group_by_environment(specs_big, stru_big, cutoff_2body=12, cutoff_3body=9, tol=0.005)
dt_ms = (time.time() - t0) * 1000
print(f"  {len(groups)} groups, sizes: {sorted([len(g) for g in groups])}  ({dt_ms:.0f}ms)")

d_Ni = dt.compute_local_descriptors('Ni', stru_big, specs_big[0][1], 12, 9)
d_Al = dt.compute_local_descriptors('Al', stru_big, specs_big[n_ni][1], 12, 9)
bc = dt.environment_distance(d_Ni, d_Al)
print(f"  BC(Ni,Al) = {bc:.6f}")
print(f"  desc shape = {d_Ni.shape}, range = [{d_Ni.min():.2e}, {d_Ni.max():.2e}]")
