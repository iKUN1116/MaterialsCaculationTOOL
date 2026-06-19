# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import math
from collections import deque

import numpy as np
from pymatgen.core import Element, PeriodicSite


# ═══════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════

_EPS = 1e-15

# Default tolerance for Bray-Curtis distance over the unified
# (2-body + 3-body merged) descriptor pool.
DEFAULT_TOLERANCE = 0.002



# ═══════════════════════════════════════════════════════════════════════
#  Local environment descriptors  —  unified pool (single sorted vector)
#
#  Optimized 2026-06-18:
#    - Radial weight: log(1+Z) → Z (direct atomic number, wider dynamic range)
#    - Cutoff functions: both _fc_cosine and _fc_power now scale by cutoff,
#      amplifying the radial separation between shells
#    - 3-body radial part: also uses Z · _fc_cosine(r, cutoff_3body)
#    - 2-body terms squared: [Z·fc(r)]², making 2-body scale as ~r² to
#      match 3-body fc_i·fc_j ≈ r² — numerically balanced unified pool
#    - Verified on BCC/FCC/HCP/Ni₃Al 1×1×1 – 5×5×5 with cutoff 6-12 Å
# ═══════════════════════════════════════════════════════════════════════

def _fc_cosine(r, cutoff):
    """Cosine cutoff: ½(1 + cos(π·r / cutoff)) · cutoff."""
    return 0.5 * (1.0 + math.cos(math.pi * r / cutoff)) * cutoff


def _fc_power(r, cutoff, n):
    """Power-law cutoff: (1 − r / cutoff)^n · cutoff."""
    return (1.0 - r / cutoff) ** n * cutoff


def compute_local_descriptors(
    specie,
    structure,
    frac_site,
    cutoff_2body=10.0,
    cutoff_3body=6.0,
    power_n=2,
):
    """Compute a unified local-environment descriptor for a probe at *frac_site*.

    Builds 2-body (radial) and 3-body (angular) contributions and merges
    them into a **single sorted vector**.  No grouping by atomic number —
    all neighbour contributions flow into one pool regardless of which
    chemical species they originate from.

    The 2-body part uses **two cutoff shapes** on the same *cutoff_2body*,
    each weighted by Z and squared — this makes 2-body terms scale as ~r²
    (matching 3-body fc_i·fc_j ≈ r²) so the unified pool is numerically
    balanced::

        cosine:  [Z_nn · ½(1 + cos(π·r / cutoff_2body)) · cutoff_2body]²
        power:   [Z_nn · (1 − r / cutoff_2body)^n · cutoff_2body]²

    The cosine channel preserves the original behaviour.  The power channel
    gives near neighbours more weight and suppresses distant contributions
    more aggressively — better for discriminating first-shell differences.

    Each 3-body neighbour pair contributes **two** angular forms::

        f_c(r_i) · f_c(r_j) · ½(1 + cos θ_ij)        (alignment)
        f_c(r_i) · f_c(r_j) · ½(1 − cos θ_ij)        (anti-alignment)

    where f_c(r) = Z_nn · ½(1 + cos(π·r / cutoff_3body)) · cutoff_3body.

    Self-terms (probe with itself at r=0, cos θ=1)::

        2-body self              : Z_probe²
        3-body self (alignment)  : Z_probe²

    Parameters
    ----------
    specie : str
        Chemical symbol of the probe.
    structure : pymatgen.Structure
    frac_site : np.ndarray
        Fractional coordinates of the probe.
    cutoff_2body, cutoff_3body : float
        Radial cutoffs (Å).
    power_n : int
        Exponent for the power-law 2-body channel (default 2).

    Returns
    -------
    desc : np.ndarray (1-D, float64)
        All descriptor values sorted in descending order.
    """
    center = PeriodicSite(specie, frac_site, structure.lattice)
    z_probe = Element(specie).Z

    neighs_2 = structure.get_neighbors(center, cutoff_2body)
    neighs_3 = structure.get_neighbors(center, cutoff_3body)

    desc_2body = []
    desc_3body = []

    # ---- 2-body (radial): cosine channel -------------------------------
    for nn in neighs_2:
        fc = float(nn.specie.Z) * _fc_cosine(nn.nn_distance, cutoff_2body)
        desc_2body.append(fc * fc)

    # ---- 2-body (radial): power-law channel, same cutoff ---------------
    for nn in neighs_2:
        fc = float(nn.specie.Z) * _fc_power(nn.nn_distance, cutoff_2body, power_n)
        desc_2body.append(fc * fc)

    # 2-body self-term
    desc_2body.append(float(z_probe * z_probe))

    # ---- 3-body (angular) ----------------------------------------------
    n3 = len(neighs_3)
    if n3 > 1:
        fc_data = [
            (float(nn.specie.Z) * _fc_cosine(nn.nn_distance, cutoff_3body),
             nn.nn_distance,
             nn.coords - center.coords)
            for nn in neighs_3
        ]

        for i in range(n3):
            fc_i, di, ri_vec = fc_data[i]
            if di < 1e-8:
                continue
            for j in range(i + 1, n3):
                fc_j, dj, rj_vec = fc_data[j]
                if dj < 1e-8:
                    continue

                cos_theta = np.dot(ri_vec, rj_vec) / (di * dj)
                cos_theta = max(-1.0, min(1.0, cos_theta))

                # alignment form:  ½(1 + cos θ)  —  favours parallel vectors
                angular_plus = 0.5 * (1.0 + cos_theta)
                desc_3body.append(fc_i * fc_j * angular_plus)

                # anti-alignment form:  ½(1 − cos θ)  —  favours anti-parallel vectors
                angular_minus = 0.5 * (1.0 - cos_theta)
                desc_3body.append(fc_i * fc_j * angular_minus)

    # 3-body self-term
    desc_3body.append(float(z_probe * z_probe))

    # ---- merge & sort --------------------------------------------------
    desc_2body.extend(desc_3body)
    desc_2body.sort(reverse=True)

    return np.array(desc_2body, dtype=np.float64)


# ═══════════════════════════════════════════════════════════════════════
#  Descriptor distance  —  single Bray-Curtis over the unified vector
# ═══════════════════════════════════════════════════════════════════════

def environment_distance(d1, d2):
    """Bray-Curtis dissimilarity between two unified descriptor vectors.

    Both *d1* and *d2* are sorted 1-D arrays returned by
    :func:`compute_local_descriptors`.  The shorter vector is treated as
    zero-padded to match the longer one::

        BC = Σ|a_i − b_i| / Σ(a_i + b_i)

    Parameters
    ----------
    d1, d2 : np.ndarray
        Descriptor vectors (sorted descending).

    Returns
    -------
    float
        Scalar in [0, 1]; 0 means identical, 1 means completely disjoint.
    """
    n1, n2 = len(d1), len(d2)
    share = min(n1, n2)

    # Overlapping region: both have values
    diff = np.sum(np.abs(d1[:share] - d2[:share]))
    total = np.sum(d1[:share] + d2[:share])

    # Tail of the longer vector acts against zeros
    if n1 > n2:
        tail = d1[share:]
        diff += np.sum(tail)
        total += np.sum(tail)
    elif n2 > n1:
        tail = d2[share:]
        diff += np.sum(tail)
        total += np.sum(tail)

    if total < _EPS:
        return 0.0
    return float(diff / total)


# ═══════════════════════════════════════════════════════════════════════
#  Environment-based grouping
# ═══════════════════════════════════════════════════════════════════════

def group_by_environment(
    candidate_specs,
    structure,
    cutoff_2body=10.0,
    cutoff_3body=6.0,
    tol=DEFAULT_TOLERANCE,
):
    """Group candidates by local environment equivalence.

    Computes the Bray-Curtis distance for every pair of candidates over
    the unified descriptor vector, builds a graph (edge if distance < *tol*),
    and returns connected components.

    Parameters
    ----------
    candidate_specs : List[Tuple[str, np.ndarray]]
        ``(species_string, fractional_coordinates)`` for each candidate.
    structure : pymatgen.Structure
        Host structure.
    cutoff_2body, cutoff_3body : float
        Radial cutoffs for descriptor computation (Å).
    tol : float
        Equivalence threshold on the Bray-Curtis distance (default 0.005).

    Returns
    -------
    groups : List[List[int]]
        Each element is a list of indices into *candidate_specs* that
        belong to the same equivalence class.
    """
    n = len(candidate_specs)
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    descriptors = [
        compute_local_descriptors(specie, structure, frac, cutoff_2body, cutoff_3body)
        for specie, frac in candidate_specs
    ]

    adj = [[] for _ in range(n)]
    for i in range(n):
        di = descriptors[i]
        for j in range(i + 1, n):
            if environment_distance(di, descriptors[j]) < tol:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    groups = []
    for i in range(n):
        if not visited[i]:
            comp = []
            queue = deque([i])
            visited[i] = True
            while queue:
                v = queue.popleft()
                comp.append(v)
                for u in adj[v]:
                    if not visited[u]:
                        visited[u] = True
                        queue.append(u)
            groups.append(comp)

    return groups
