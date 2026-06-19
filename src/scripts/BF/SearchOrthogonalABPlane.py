#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Search for near-orthogonal basis vectors in the a-b plane.

Given lattice vectors a and b, this script enumerates integer linear
combinations u*a + v*b (within [-max, max]) and finds pairs whose
angle is closest to 90 degrees, i.e., a nearly orthogonal 2D basis
lying in the a-b plane.
"""

import sys
import itertools
import numpy as np
import logging
from pathlib import Path
from dataclasses import dataclass

sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, structure_io, output_utils

# ----------------------------------------
# Logger
# ----------------------------------------
logger = logging.getLogger(__name__)

# ----------------------------------------
# Constants
# ----------------------------------------
DEFAULT_PARAMS = {
    "function": "BF/SearchOrthogonalABPlane",
    "input_structure": "POSCAR",
    "max_plane_search": 10,
    "keep_a": None,        # True / False / None
    "output": "plane_search_results.txt",
}

TOP_N = 50  # number of top results to output


# ----------------------------------------
# Candidate dataclass
# ----------------------------------------
@dataclass(slots=True)
class Candidate:
    """A candidate pair of near-orthogonal vectors in the a-b plane.

    Stored in sort order: (deviation, area) — deviation from 90° first,
    then parallelogram area as tie-breaker (smaller is better).
    """
    idx_a: tuple   # (u, v, 0)  miller-like indices for first vector
    idx_b: tuple   # (u, v, 0)  miller-like indices for second vector
    angle: float   # degrees
    deviation: float  # abs(90 - angle)
    area: float    # ||cross(a_new, b_new)||

    def __lt__(self, other: "Candidate") -> bool:
        return (self.deviation, self.area) < (other.deviation, other.area)


# ----------------------------------------
# Helpers
# ----------------------------------------
def _angle_between(u: np.ndarray, v: np.ndarray,
                   nu: float, nv: float) -> float:
    """Angle in degrees given precomputed norms (avoids recomputation)."""
    cos_theta = np.dot(u, v) / (nu * nv)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def _precompute_vectors(a_vec: np.ndarray, b_vec: np.ndarray,
                        index_range: range):
    """Return (uv_pairs, vectors, norms) for all valid u,v combinations.

    uv_pairs[i] = (u, v)
    vectors[i]  = u*a_vec + v*b_vec
    norms[i]    = ||vectors[i]||
    """
    uv_pairs = []
    vectors = []
    norms = []
    for u, v in itertools.product(index_range, repeat=2):
        if u == 0 and v == 0:
            continue
        uv_pairs.append((u, v))
        vec = u * a_vec + v * b_vec
        vectors.append(vec)
        norms.append(float(np.linalg.norm(vec)))
    return uv_pairs, vectors, norms


# ----------------------------------------
# Main search
# ----------------------------------------
def SearchOrthogonalABPlane(params_dict: dict | None = None) -> None:
    """Search for near-orthogonal basis vectors in the a-b plane.

    Parameters
    ----------
    params_dict : dict, optional
        - max_plane_search (int): search range [-M, M] for u, v indices.
        - keep_a (bool | None):
            None  — search all unordered pairs of vectors.
            True  — fix first vector = a, search second vector.
            False — fix first vector = b (second vector is searched).
        - input_structure (str): path to input structure file.
        - output (str): output file path.
    """
    # ---- parameters ----
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("SearchOrthogonalABPlane started")

    try:
        max_index = int(params["max_plane_search"])
        keep_a = params["keep_a"]
        output_file = params["output"]

        # ---- load structure ----
        bulk = structure_io.read_single_structure(params["input_structure"])
        a_vec, b_vec, _ = bulk.lattice.matrix
        index_range = range(-max_index, max_index + 1)

        # ---- precompute all a-b plane vectors (once) ----
        uv_pairs, vectors, norms = _precompute_vectors(a_vec, b_vec, index_range)
        n_vecs = len(vectors)
        candidates: list[Candidate] = []

        # ---- search ----
        if keep_a is None:
            # Enumerate unordered pairs (i < j) — halves the search space
            # vs the original nested-product approach while keeping the
            # same result set.
            for i in range(n_vecs):
                vi, ni = vectors[i], norms[i]
                idx_i = uv_pairs[i] + (0,)
                for j in range(i + 1, n_vecs):
                    ang = _angle_between(vi, vectors[j], ni, norms[j])
                    area = float(np.linalg.norm(np.cross(vi, vectors[j])))
                    candidates.append(Candidate(
                        idx_a=idx_i,
                        idx_b=uv_pairs[j] + (0,),
                        angle=ang,
                        deviation=abs(90.0 - ang),
                        area=area,
                    ))
        else:
            # One vector fixed: either a or b.
            ref_vec = a_vec if keep_a else b_vec
            ref_idx = (1, 0, 0) if keep_a else (0, 1, 0)
            ref_norm = float(np.linalg.norm(ref_vec))

            for i in range(n_vecs):
                ang = _angle_between(ref_vec, vectors[i], ref_norm, norms[i])
                area = float(np.linalg.norm(np.cross(ref_vec, vectors[i])))
                u, v = uv_pairs[i]
                if keep_a:
                    candidates.append(Candidate(
                        idx_a=ref_idx,
                        idx_b=(u, v, 0),
                        angle=ang, deviation=abs(90.0 - ang), area=area,
                    ))
                else:
                    candidates.append(Candidate(
                        idx_a=(u, v, 0),
                        idx_b=ref_idx,
                        angle=ang, deviation=abs(90.0 - ang), area=area,
                    ))

        if not candidates:
            logger.warning("No candidates found.")
            logger.info("SearchOrthogonalABPlane done")
            logger.info(output_utils.SEP)
            return

        # ---- sort: deviation first, then area ----
        candidates.sort()

        # ---- write output ----
        num_out = min(TOP_N, len(candidates))
        hdr = (
            f"  {'ua va wa':>9s}  {'ub vb wb':>9s}  "
            f"{'Angle':>8s}  {'Deviation':>10s}  {'Area':>12s}"
        )
        logger.info(hdr)
        with open(output_file, "w") as f:
            f.write("# " + hdr.strip() + "\n")

            for c in candidates[:num_out]:
                ua, ub = c.idx_a, c.idx_b
                ua_str = f"{ua[0]:d} {ua[1]:d} {ua[2]:d}"
                ub_str = f"{ub[0]:d} {ub[1]:d} {ub[2]:d}"
                line = (
                    f"  {ua_str:>9s}  {ub_str:>9s}  "
                    f"{c.angle:>8.2f}  {c.deviation:>10.4f}  {c.area:>12.6f}\n"
                )
                f.write(line)
                logger.info(line.rstrip())

        # ---- best result ----
        best = candidates[0]
        logger.info("Best candidate:")
        logger.info(
            f"a_indices={best.idx_a}, b_indices={best.idx_b}, "
            f"angle={best.angle:.4f}, deviation={best.deviation:.6f}, "
            f"area={best.area:.6f}"
        )
        logger.info("SearchOrthogonalABPlane done")
        logger.info(output_utils.SEP)

    except Exception:
        logger.error("SearchOrthogonalABPlane failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise


def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    """Interactive parameter entry point."""
    params = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    SearchOrthogonalABPlane(params)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure max_plane_search", args
    )
    SearchOrthogonalABPlane(params)
