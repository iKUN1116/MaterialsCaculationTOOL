#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from pymatgen.core import Element

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, descriptor_tools, output_utils, structure_io

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "AS/ReplaceEquivalentAtoms",
    "input_structure": "POSCAR",
    "output": "move",
    "target_element": "all",
    "replacement_element": "Li",
    "all_tol": 0.002,
    "cutoff_for_equ": 12,
}


def _replace_preserve_props(st, idx, elem):
    """Replace site *idx* with *elem*, keeping its site properties."""
    orig = st[idx].properties
    st.replace(idx, Element(elem))
    for k, v in orig.items():
        if k not in st[idx].properties:
            st[idx].properties[k] = v


def ReplaceEquivalentAtoms(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("ReplaceEquivalentAtoms started")

    try:
        input_path = Path(params["input_structure"])
        output_dir = Path(params["output"])
        target_element = params["target_element"]
        replacement_element = params["replacement_element"]
        cutoff_for_equ = params["cutoff_for_equ"]
        tol = params["all_tol"]

        # ---- load structure -------------------------------------------
        stru = structure_io.read_single_structure(input_path)

        # ---- collect candidates ---------------------------------------
        if target_element is None or target_element == "" or target_element == "all":
            candidate_indices = list(range(len(stru)))
        else:
            if isinstance(target_element, str):
                target_element = [target_element]
            candidate_indices = [
                i for i, site in enumerate(stru)
                if site.species_string in target_element
            ]

        if not candidate_indices:
            raise RuntimeError("No candidate atoms found for replacement.")

        # ---- build (specie, frac_coords) list -------------------------
        candidate_specs: List[Tuple[str, np.ndarray]] = [
            (stru[idx].species_string, stru[idx].frac_coords)
            for idx in candidate_indices
        ]

        # ---- group by local environment -------------------------------
        #
        # 2-body cutoff = cutoff_for_equ, 3-body cutoff = ¾·cutoff_for_equ.
        # Host atoms are part of the lattice — the angular cutoff captures
        # the full angular correlation among neighbouring shells.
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
            tol, len(groups_raw), len(candidate_indices),
            cutoff_for_equ,
        )

        # Map indices back to original structure indices
        groups = [[candidate_indices[i] for i in g] for g in groups_raw]

        # ---- pick representatives (closest to supercell centre) -------
        center_cart = stru.lattice.get_cartesian_coords([0.5, 0.5, 0.5])
        def _cart_dist(idx):
            return float(np.linalg.norm(stru[idx].coords - center_cart))

        representatives = []
        for group in groups:
            representatives.append(min(group, key=_cart_dist))

        representatives.sort(key=_cart_dist)

        logger.info("Inequivalent atom groups: %d", len(representatives))

        # ---- generate output structures -------------------------------
        basic_tools.ensure_directory(output_dir, False)
        all_structure = stru.copy()

        for i, rep_idx in enumerate(representatives):
            stru_copy = stru.copy()
            _replace_preserve_props(stru_copy, rep_idx, replacement_element)
            stru_copy.sort()

            subdir = output_dir / f"strain_{i + 1}"
            basic_tools.ensure_directory(subdir, False)
            structure_io.write_structures(
                stru_copy, str(subdir / "POSCAR"), True, "vasp", direct=True,
            )

            _replace_preserve_props(all_structure, rep_idx, replacement_element)

        all_structure.sort()
        structure_io.write_structures(
            all_structure, str(output_dir / "POSCAR"), True, "vasp", direct=True,
        )
        logger.info("All structures written to %s", output_dir)
        logger.info("ReplaceEquivalentAtoms done")
        logger.info(output_utils.SEP)

    except Exception:
        logger.error("ReplaceEquivalentAtoms failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


def GenerateInputFile():
    """Generate default ReplaceEquivalentAtoms input file."""
    composite_tools.generate_input_file(DEFAULT_PARAMS)


def InteractiveInterface():
    """Interactive execution."""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    ReplaceEquivalentAtoms(params)


def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, args,
        "input_structure target_element replacement_element all_tol cutoff_for_equ",
    )
    ReplaceEquivalentAtoms(params)
