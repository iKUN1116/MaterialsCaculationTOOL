#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pyvoro2 as pv
from pymatgen.core import PeriodicSite, Structure

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, descriptor_tools, output_utils, structure_io

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "AS/CrystalInterstitialBuilder",
    "input_structure": "POSCAR",
    "output": "move",
    "input_specie": "H",
    "is_bcc": "False",
    "all_tol": 0.002,
    "merge_tol": 1,
    "cutoff_for_equ": 12,
    "cutoff_for_type": "0",
    "neighbor_nums_of_type": "0 0",
}


# ═══════════════════════════════════════════════════════════════════════
#  Voronoi helpers
# ═══════════════════════════════════════════════════════════════════════

def voronoi_interstitial_sites(structure: Structure) -> np.ndarray:
    lattice = structure.lattice
    cell = pv.PeriodicCell(vectors=structure.lattice.matrix)
    cells = pv.compute(
        points=structure.cart_coords,
        domain=cell,
        mode="standard",
        return_vertices=True,
        return_faces=False,
        return_adjacency=False,
        duplicate_check="raise",
    )
    frac_sites = []
    for c in cells:
        for v in c["vertices"]:
            frac_sites.append(lattice.get_fractional_coords(v))
    return np.array(frac_sites)


def merge_sites(
    frac_sites: np.ndarray, structure: Structure, tol: float,
) -> np.ndarray:
    """Merge Voronoi vertices closer than *tol* (Å) and remove those too
    close to existing host atoms."""
    lattice = structure.lattice
    candidates = list(frac_sites)
    clusters = []

    while candidates:
        seed = candidates.pop(0)
        cluster = [seed]
        remain = []
        for s in candidates:
            if lattice.get_distance_and_image(seed, s)[0] < tol:
                cluster.append(s)
            else:
                remain.append(s)
        candidates = remain
        clusters.append(cluster)

    # Periodic averaging of fractional coordinates
    merged = []
    for cluster in clusters:
        cluster = np.array(cluster)
        mean_complex = np.exp(2j * np.pi * cluster).mean(axis=0)
        mean_frac = np.angle(mean_complex) / (2 * np.pi)
        mean_frac -= np.floor(mean_frac)
        mean_frac[np.isclose(mean_frac, 1.0)] = 0.0
        merged.append(mean_frac)

    # Remove sites too close to existing atoms
    to_remove = set()
    for site in structure.frac_coords:
        for idx, candidate in enumerate(merged):
            if idx in to_remove:
                continue
            if lattice.get_distance_and_image(site, candidate)[0] < tol:
                to_remove.add(idx)

    merged = [m for i, m in enumerate(merged) if i not in to_remove]
    return np.array(merged)


def _pad_site_properties(st: Structure) -> None:
    """Ensure the last site has the same property keys as the first.

    When an interstitial is appended via ``Structure.append()``,
    the new site may lack properties (e.g. ``selective_dynamics``)
    that exist on the host atoms.  Copy them from the first site
    with the same value so that VASP POSCAR writing doesn't error.
    """
    if len(st) < 2:
        return
    ref = st[0].properties
    last = st[-1]
    for k, v in ref.items():
        if k not in last.properties:
            last.properties[k] = v


def _bcc_interstitial_sites(
    voro_sites: np.ndarray, structure: Structure,
) -> np.ndarray:
    """Augment Voronoi vertices with BCC octahedral midpoints.

    Estimates the BCC lattice constant from nearest-neighbour distances
    (averaged over a random sample of atoms), then adds midpoints of
    atom pairs whose separation matches the estimated NN distance within
    5 % tolerance.

    Returns the stacked array of Voronoi + BCC sites.
    """
    rng = np.random.default_rng(42)
    sample = rng.choice(
        len(structure), size=min(50, len(structure)), replace=False,
    )
    nn_dists = []
    for i in sample:
        neighs = structure.get_neighbors(structure[int(i)], 4.0)
        if len(neighs) > 0:
            nn_dists.append(neighs[0].nn_distance)
    stru_a = float(np.mean(nn_dists)) if nn_dists else 3.0

    bcc_dist_tol = 0.05
    frac_sites = []
    for site in structure:
        neighs = structure.get_neighbors(site, stru_a + 2.0)
        for nn in neighs:
            if abs(nn.nn_distance - stru_a) / stru_a <= bcc_dist_tol:
                midpoint = (site.coords + nn.coords) / 2.0
                frac_sites.append(
                    structure.lattice.get_fractional_coords(midpoint)
                )

    if frac_sites:
        return np.vstack([voro_sites, np.array(frac_sites)])
    return voro_sites


# ═══════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════

def CrystalInterstitialBuilder(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("CrystalInterstitialBuilder started")

    try:
        input_path = Path(params["input_structure"])
        output_dir = Path(params["output"])
        input_specie = params["input_specie"]
        cutoff_for_type = params["cutoff_for_type"]
        neighbor_nums_of_type = params["neighbor_nums_of_type"]
        cutoff_for_equ = params["cutoff_for_equ"]
        tol = params["all_tol"]
        merge_tol = params["merge_tol"]

        # ---- load structure -------------------------------------------
        stru = structure_io.read_single_structure(input_path)
        is_bcc = params["is_bcc"]
        if is_bcc:
            logger.info("BCC mode: enabled")

        # ---- collect interstitial candidates --------------------------
        voro_sites = voronoi_interstitial_sites(stru)
        if is_bcc:
            interstitial_sites = _bcc_interstitial_sites(voro_sites, stru)
        else:
            interstitial_sites = voro_sites

        if len(interstitial_sites) == 0:
            raise RuntimeError(
                "No interstitial sites found.  Check the input structure "
                "or increase merge_tol."
            )

        interstitial_sites = merge_sites(interstitial_sites, stru, merge_tol)
        logger.info("Merged interstitial sites: %d", len(interstitial_sites))

        if len(interstitial_sites) == 0:
            raise RuntimeError(
                "All interstitial sites were removed during merging. "
                "Reduce merge_tol (currently %.2f) or check the input "
                "structure." % merge_tol
            )

        # ---- filter by coordination number (optional) -----------------
        cn_lo, cn_hi = neighbor_nums_of_type
        if cutoff_for_type != 0 and not (cn_lo == 0 and cn_hi == 0):
            filtered = []
            for frac in interstitial_sites:
                center = PeriodicSite(input_specie, frac, stru.lattice)
                neighs = stru.get_neighbors(center, cutoff_for_type)
                if cn_lo <= len(neighs) <= cn_hi:
                    filtered.append(frac)
            interstitial_sites = np.array(filtered)
            logger.info("After CN filtering: %d", len(interstitial_sites))

            if len(interstitial_sites) == 0:
                raise RuntimeError(
                    "All interstitial sites were removed by coordination-"
                    "number filtering.  Relax the neighbor_nums_of_type "
                    "range or increase cutoff_for_type."
                )

        # ---- build (specie, frac_coords) list -------------------------
        candidate_specs: List[Tuple[str, np.ndarray]] = [
            (input_specie, frac) for frac in interstitial_sites
        ]

        # ---- group by local environment -------------------------------
        #
        # 2-body cutoff = cutoff_for_equ, 3-body cutoff = ¾·cutoff_for_equ.
        # Same ratio as ReplaceEquivalentAtoms for consistency.
        #
        groups_raw = descriptor_tools.group_by_environment(
            candidate_specs, stru,
            cutoff_2body=cutoff_for_equ,
            cutoff_3body=3 * cutoff_for_equ / 4,
            tol=tol,
        )
        logger.info(
            "Bray-Curtis clustering (tol=%.4f): %d groups from %d candidates "
            "(cutoff=%.1f Å)",
            tol, len(groups_raw), len(interstitial_sites),
            cutoff_for_equ,
        )

        # Map indices back to fractional coordinates
        groups = [[interstitial_sites[i] for i in g] for g in groups_raw]

        # ---- pick representatives (closest to supercell centre) -------
        center_cart = stru.lattice.get_cartesian_coords([0.5, 0.5, 0.5])
        def _cart_dist(frac):
            cart = stru.lattice.get_cartesian_coords(frac)
            return float(np.linalg.norm(cart - center_cart))

        representatives = []
        for group in groups:
            representatives.append(min(group, key=_cart_dist))

        representatives.sort(key=_cart_dist)

        logger.info("Inequivalent interstitial groups: %d", len(representatives))

        # ---- generate output structures -------------------------------
        basic_tools.ensure_directory(output_dir, False)
        all_structure = stru.copy()

        for i, rep in enumerate(representatives):
            stru_copy = stru.copy()
            stru_copy.append(input_specie, rep, coords_are_cartesian=False)
            _pad_site_properties(stru_copy)
            stru_copy.sort()

            subdir = output_dir / f"strain_{i + 1}"
            basic_tools.ensure_directory(subdir, False)
            structure_io.write_structures(
                stru_copy, str(subdir / "POSCAR"), True, "vasp", direct=True,
            )

            all_structure.append(input_specie, rep, coords_are_cartesian=False)
            _pad_site_properties(all_structure)

        all_structure.sort()
        structure_io.write_structures(
            all_structure, str(output_dir / "POSCAR"), True, "vasp", direct=True,
        )
        logger.info("All structures written to %s", output_dir)
        logger.info("CrystalInterstitialBuilder done")
        logger.info(output_utils.SEP)

    except Exception:
        logger.error("CrystalInterstitialBuilder failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


def GenerateInputFile():
    """Generate default CrystalInterstitialBuilder input file."""
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    """Interactive execution."""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    CrystalInterstitialBuilder(params)


def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, args,
        "input_structure input_specie all_tol cutoff_for_equ merge_tol",
    )
    CrystalInterstitialBuilder(params)
