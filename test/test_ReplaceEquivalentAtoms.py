#!/usr/bin/env python3
"""Comprehensive test for AS/ReplaceEquivalentAtoms — find reasonable
default cutoff and tol values.

Tests across BCC (W), FCC (Al), HCP (Mg), and Ni3Al (L1₂) structures,
from 1×1×1 through 5×5×5 supercells.

Expected results:
  - BCC / FCC / HCP (single-element): 1 equivalent group (all atoms equivalent)
  - Ni3Al (L1₂): 2 equivalent groups (Ni sites ≠ Al sites)
"""

import sys, os, logging, itertools, time, math
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.WARNING, format="%(message)s")
logger = logging.getLogger("test")

import numpy as np
from pymatgen.core import Structure, Lattice, Element

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from scripts.AS.ReplaceEquivalentAtoms import ReplaceEquivalentAtoms
from utils.descriptor_tools import group_by_environment, compute_local_descriptors


# ═══════════════════════════════════════════════════════════════════════
#  Structure builders
# ═══════════════════════════════════════════════════════════════════════

def make_bcc_W(a=3.165):
    """BCC W — conventional cell with 2 atoms."""
    return Structure(
        Lattice([[a, 0, 0], [0, a, 0], [0, 0, a]]),
        ["W", "W"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )


def make_fcc_Al(a=4.05):
    """FCC Al — conventional cell with 4 atoms."""
    return Structure(
        Lattice([[a, 0, 0], [0, a, 0], [0, 0, a]]),
        ["Al", "Al", "Al", "Al"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
    )


def make_hcp_Mg(a=3.21, c=None):
    """HCP Mg — conventional cell with 2 atoms."""
    if c is None:
        c = a * math.sqrt(8.0 / 3.0)  # ideal c/a ratio
    return Structure(
        Lattice([
            [a, 0.0, 0.0],
            [-a / 2, a * math.sqrt(3) / 2, 0.0],
            [0.0, 0.0, c],
        ]),
        ["Mg", "Mg"],
        [
            [0.0, 0.0, 0.0],
            [1.0 / 3.0, 2.0 / 3.0, 0.5],
        ],
    )


def make_ni3al(a=3.57):
    """Ni3Al L1₂ — conventional cubic cell with 4 atoms (1 Al + 3 Ni)."""
    return Structure(
        Lattice([[a, 0, 0], [0, a, 0], [0, 0, a]]),
        ["Al", "Ni", "Ni", "Ni"],
        [
            [0.0, 0.0, 0.0],      # Al at corner
            [0.0, 0.5, 0.5],      # Ni at face center (yz)
            [0.5, 0.0, 0.5],      # Ni at face center (xz)
            [0.5, 0.5, 0.0],      # Ni at face center (xy)
        ],
    )


def make_supercell(stru, scaling):
    """Build a supercell."""
    sc = stru.copy()
    sc.make_supercell(scaling)
    return sc


# ═══════════════════════════════════════════════════════════════════════
#  Test harness
# ═══════════════════════════════════════════════════════════════════════

def run_grouping(stru, cutoff, tol, target_element="all"):
    """Run group_by_environment and return number of groups + timing."""
    if target_element is None or target_element == "" or target_element == "all":
        candidates = list(range(len(stru)))
    else:
        if isinstance(target_element, str):
            target_element = [target_element]
        candidates = [
            i for i, site in enumerate(stru)
            if site.species_string in target_element
        ]

    candidate_specs = [
        (stru[idx].species_string, stru[idx].frac_coords)
        for idx in candidates
    ]

    t0 = time.perf_counter()
    groups = group_by_environment(
        candidate_specs, stru,
        cutoff_2body=cutoff,
        cutoff_3body=3 * cutoff / 4,
        tol=tol,
    )
    elapsed = time.perf_counter() - t0

    # Map back to original indices
    groups_idx = [[candidates[i] for i in g] for g in groups]

    return groups_idx, elapsed


def check_groups(structure, cutoff, tol, expected_groups, label,
                 target_element="all"):
    """Run grouping and verify expected number of groups.

    Returns (passed: bool, ngroups: int, time: float, detail: str)
    """
    groups, elapsed = run_grouping(structure, cutoff, tol, target_element)
    ngroups = len(groups)
    passed = (ngroups == expected_groups)

    # Build detail string
    group_sizes = sorted([len(g) for g in groups])
    species_per_group = []
    for g in groups:
        sp_set = set(structure[i].species_string for i in g)
        species_per_group.append(",".join(sorted(sp_set)))

    detail = f"groups={ngroups} sizes={group_sizes} species={species_per_group}"

    return passed, ngroups, elapsed, detail


# ═══════════════════════════════════════════════════════════════════════
#  Main test runner
# ═══════════════════════════════════════════════════════════════════════

CUTOFFS = [6, 8, 10, 12]
TOLS = [0.001, 0.003, 0.005, 0.008, 0.01, 0.02]
SUPERCELL_SIZES = [
    (1, 1, 1),
    (2, 2, 2),
    (3, 3, 3),
    (4, 4, 4),
    (5, 5, 5),
]

STRUCTURES = {
    "BCC-W":    (make_bcc_W,    1),
    "FCC-Al":   (make_fcc_Al,   1),
    "HCP-Mg":   (make_hcp_Mg,   1),
    "Ni3Al":    (make_ni3al,    2),
}


def main():
    print("=" * 80)
    print("ReplaceEquivalentAtoms — Comprehensive Parameter Sweep")
    print("=" * 80)

    # ── Phase 1: Sweep base unit cells ───────────────────────────────
    print("\n" + "─" * 80)
    print("Phase 1: Base unit cells (1×1×1) — parameter sweep")
    print("─" * 80)

    for name, (builder, expected) in STRUCTURES.items():
        base = builder()
        natoms = len(base)
        print(f"\n{'='*60}")
        print(f"  {name}  (natoms={natoms}, expected_groups={expected})")
        print(f"  {'cutoff':>8s}  {'tol':>8s}  {'result':>8s}  {'time_s':>8s}  detail")

        for cutoff in CUTOFFS:
            for tol in TOLS:
                passed, ng, t, detail = check_groups(
                    base, cutoff, tol, expected, f"{name}_1x1x1"
                )
                status = "✓" if passed else "✗ FAIL"
                print(f"  {cutoff:>8.1f}  {tol:>8.4f}  {status:>8s}  {t:>8.3f}  {detail}")

    # ── Phase 2: Supercell scaling ───────────────────────────────────
    print("\n\n" + "─" * 80)
    print("Phase 2: Supercell scaling — fixed cutoff=8, tol=0.005")
    print("─" * 80)

    REF_CUTOFF = 8
    REF_TOL = 0.005

    for name, (builder, expected) in STRUCTURES.items():
        print(f"\n  {name}:")
        print(f"  {'supercell':>12s}  {'natoms':>8s}  {'result':>8s}  {'time_s':>8s}  detail")

        for sc in SUPERCELL_SIZES:
            stru = make_supercell(builder(), sc)
            natoms = len(stru)
            label = f"{sc[0]}x{sc[1]}x{sc[2]}"
            passed, ng, t, detail = check_groups(
                stru, REF_CUTOFF, REF_TOL, expected,
                f"{name}_{label}",
            )
            status = "✓" if passed else "✗ FAIL"
            print(f"  {label:>12s}  {natoms:>8d}  {status:>8s}  {t:>8.3f}  {detail}")

    # ── Phase 3: Cutoff sensitivity on largest supercell ─────────────
    print("\n\n" + "─" * 80)
    print("Phase 3: Cutoff sensitivity on 5×5×5 supercells (tol=0.005)")
    print("─" * 80)

    for name, (builder, expected) in STRUCTURES.items():
        stru = make_supercell(builder(), (5, 5, 5))
        natoms = len(stru)
        print(f"\n  {name} 5×5×5 (natoms={natoms}, expected_groups={expected}):")
        print(f"  {'cutoff':>8s}  {'result':>8s}  {'time_s':>8s}  detail")

        for cutoff in CUTOFFS:
            passed, ng, t, detail = check_groups(
                stru, cutoff, REF_TOL, expected, f"{name}_5x5x5"
            )
            status = "✓" if passed else "✗ FAIL"
            print(f"  {cutoff:>8.1f}  {status:>8s}  {t:>8.3f}  {detail}")

    # ── Phase 4: Tol sensitivity on largest supercell ────────────────
    print("\n\n" + "─" * 80)
    print("Phase 4: Tol sensitivity on 5×5×5 supercells (cutoff=8)")
    print("─" * 80)

    for name, (builder, expected) in STRUCTURES.items():
        stru = make_supercell(builder(), (5, 5, 5))
        natoms = len(stru)
        print(f"\n  {name} 5×5×5 (natoms={natoms}, expected_groups={expected}):")
        print(f"  {'tol':>8s}  {'result':>8s}  {'time_s':>8s}  detail")

        for tol in TOLS:
            passed, ng, t, detail = check_groups(
                stru, REF_CUTOFF, tol, expected, f"{name}_5x5x5"
            )
            status = "✓" if passed else "✗ FAIL"
            print(f"  {tol:>8.4f}  {status:>8s}  {t:>8.3f}  {detail}")

    # ── Phase 5: Ni3Al element-specific targeting ────────────────────
    print("\n\n" + "─" * 80)
    print("Phase 5: Ni3Al element-specific targeting")
    print("─" * 80)

    ni3al = make_ni3al()
    for sc_size in [(1, 1, 1), (2, 2, 2), (3, 3, 3)]:
        stru = make_supercell(ni3al, sc_size)
        label = f"{sc_size[0]}x{sc_size[1]}x{sc_size[2]}"
        natoms = len(stru)
        print(f"\n  Ni3Al {label} (natoms={natoms}):")

        # Test targeting "Ni" only — should find 1 group (all Ni equivalent)
        for target, exp in [("Ni", 1), ("Al", 1), ("all", 2)]:
            passed, ng, t, detail = check_groups(
                stru, REF_CUTOFF, REF_TOL, exp,
                f"Ni3Al_{label}_{target}", target_element=target,
            )
            status = "✓" if passed else "✗ FAIL"
            print(f"    target={target:>5s}  expect={exp}  got={ng}  {status}  ({t:.3f}s)  {detail}")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)

    # Count total failures
    total = 0
    failures = 0

    # Re-run quick count
    for name, (builder, expected) in STRUCTURES.items():
        for sc in SUPERCELL_SIZES:
            stru = make_supercell(builder(), sc)
            total += 1
            passed, ng, t, detail = check_groups(
                stru, REF_CUTOFF, REF_TOL, expected, ""
            )
            if not passed:
                failures += 1
                print(f"  FAIL: {name} {sc} → got {ng} groups, expected {expected}")

    if failures == 0:
        print(f"\n  All {total} tests PASSED with cutoff={REF_CUTOFF}, tol={REF_TOL}")
    else:
        print(f"\n  {failures}/{total} tests FAILED with cutoff={REF_CUTOFF}, tol={REF_TOL}")

    print()

    # ── Phase 6: Test the full ReplaceEquivalentAtoms pipeline ───────
    print("─" * 80)
    print("Phase 6: Full ReplaceEquivalentAtoms pipeline tests")
    print("─" * 80)

    import tempfile, shutil

    test_dir = Path(tempfile.mkdtemp(prefix="replace_equiv_test_"))
    print(f"  Test dir: {test_dir}")

    for name, (builder, expected) in STRUCTURES.items():
        for sc in [(1, 1, 1), (3, 3, 3)]:
            stru = make_supercell(builder(), sc)
            label = f"{sc[0]}x{sc[1]}x{sc[2]}"
            poscar_path = test_dir / f"{name}_{label}_POSCAR"
            stru.to(filename=str(poscar_path), fmt="poscar")

            out_dir = test_dir / f"{name}_{label}_out"
            try:
                ReplaceEquivalentAtoms({
                    "input_structure": str(poscar_path),
                    "output": str(out_dir),
                    "target_element": "all",
                    "replacement_element": "Li",
                    "all_tol": REF_TOL,
                    "cutoff_for_equ": REF_CUTOFF,
                })

                # Count output structures
                n_outputs = len(list(out_dir.glob("strain_*/POSCAR")))
                all_poscar = out_dir / "POSCAR"
                has_all = all_poscar.exists()
                print(f"  {name} {label}: {n_outputs} inequivalent sites, all_POSCAR={has_all}")

                # Verify the number matches expected groups
                groups, _ = run_grouping(stru, REF_CUTOFF, REF_TOL)
                ng = len(groups)
                if n_outputs == ng:
                    print(f"    ✓ output count ({n_outputs}) matches group count ({ng})")
                else:
                    print(f"    ✗ output count ({n_outputs}) != group count ({ng})")

            except Exception as e:
                print(f"  {name} {label}: ERROR — {e}")

    shutil.rmtree(test_dir)
    print(f"\n  Cleaned up {test_dir}")
    print("\nDone.")


if __name__ == "__main__":
    main()
