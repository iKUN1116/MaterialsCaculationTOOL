"""
Stroh-formalism displacement field for dislocations in anisotropic media.

Implements the anisotropic elasticity solution for straight dislocations
via the sextic Stroh formalism, compatible with atomsk's
``disloc_aniso.f90``.

Supports edge, edge_add, edge_rm, screw, and mixed dislocations.
The displacement field is a pure elastic solution — no core
regularization is applied (matching atomsk's anisotropic behaviour).

References
----------
- A.N. Stroh, *Steady State Problems in Anisotropic Elasticity*,
  J. Math. Phys. 41, 77 (1962)
- J.P. Hirth & J. Lothe, *Theory of Dislocations*, 2nd ed., Wiley (1982),
  Ch. 13
- atomsk ``src/options/disloc_aniso.f90``
"""

import logging
import numpy as np
from itertools import permutations
from pymatgen.core import Structure

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
#  9×9 index mapping (atomsk convention)
# ---------------------------------------------------------------------------
# Rows and columns of the 9×9 stiffness tensor are indexed by (a,b) pairs:
#   (1,1)->0  (1,2)->1  (1,3)->2
#   (2,1)->3  (2,2)->4  (2,3)->5
#   (3,1)->6  (3,2)->7  (3,3)->8
#
# The tensor component C_{ijkl} = C_tensor[idx9(i,j), idx9(k,l)].

_IDX9 = {
    (1, 1): 0, (1, 2): 1, (1, 3): 2,
    (2, 1): 3, (2, 2): 4, (2, 3): 5,
    (3, 1): 6, (3, 2): 7, (3, 3): 8,
}


def _idx(i: int, j: int) -> int:
    """9×9 tensor index for component (i,j) with i,j in {1,2,3}."""
    return _IDX9[(i, j)]


# ---------------------------------------------------------------------------
# Elastic-constant utilities
# ---------------------------------------------------------------------------

def cubic_elastic_constants(C11: float, C12: float, C44: float) -> dict:
    """Return full Voigt constants for a cubic crystal."""
    return {
        "C11": C11, "C22": C11, "C33": C11,
        "C23": C12, "C31": C12, "C12": C12,
        "C44": C44, "C55": C44, "C66": C44,
    }


def voigt_to_tensor(C11: float, C22: float, C33: float,
                    C23: float, C31: float, C12: float,
                    C44: float, C55: float, C66: float) -> np.ndarray:
    """Build the 9×9 stiffness tensor in atomsk's convention.

    The rows/columns use the (a,b)-pair ordering:
    (1,1) (1,2) (1,3) (2,1) (2,2) (2,3) (3,1) (3,2) (3,3).

    C_{ijkl} = C_tensor[idx(i,j), idx(k,l)].
    """
    C = np.zeros((9, 9))

    # --- diagonal normal components  C_{iiii} = Cii  ---
    C[_idx(1, 1), _idx(1, 1)] = C11
    C[_idx(2, 2), _idx(2, 2)] = C22
    C[_idx(3, 3), _idx(3, 3)] = C33

    # --- off-diagonal normal  C_{iijj} = Cjjii = C_{Voigt(I,J)} ---
    # Voigt: 1=(1,1), 2=(2,2), 3=(3,3); C_{12}=C_{1122}, C_{23}=C_{2233}, C_{31}=C_{3311}
    C[_idx(1, 1), _idx(2, 2)] = C[_idx(2, 2), _idx(1, 1)] = C12
    C[_idx(1, 1), _idx(3, 3)] = C[_idx(3, 3), _idx(1, 1)] = C31
    C[_idx(2, 2), _idx(3, 3)] = C[_idx(3, 3), _idx(2, 2)] = C23

    # --- shear components  C_{ijij} = C_{jiji} ---
    # Voigt 4=(2,3): C_{2323}=C_{3232}=C44
    C[_idx(2, 3), _idx(2, 3)] = C[_idx(3, 2), _idx(3, 2)] = C44
    C[_idx(2, 3), _idx(3, 2)] = C[_idx(3, 2), _idx(2, 3)] = C44  # C_{2332}=C_{3223}
    # Voigt 5=(1,3): C_{1313}=C_{3131}=C55
    C[_idx(1, 3), _idx(1, 3)] = C[_idx(3, 1), _idx(3, 1)] = C55
    C[_idx(1, 3), _idx(3, 1)] = C[_idx(3, 1), _idx(1, 3)] = C55
    # Voigt 6=(1,2): C_{1212}=C_{2121}=C66
    C[_idx(1, 2), _idx(1, 2)] = C[_idx(2, 1), _idx(2, 1)] = C66
    C[_idx(1, 2), _idx(2, 1)] = C[_idx(2, 1), _idx(1, 2)] = C66

    # --- coupling between normal and shear ---
    # C_{ii,jk} where i is normal and (j,k) is shear
    # Voigt couplings: (1,4)=C_{11,23}, (1,5)=C_{11,13}, (1,6)=C_{11,12}, etc.
    # atomsk: these are stored in the C_tensor as needed by the c_ik construction.
    # For most cubic cases these are zero.

    return C


# ---------------------------------------------------------------------------
# Stroh eigenvalue problem
# ---------------------------------------------------------------------------

def _solve_stroh(C: np.ndarray) -> tuple:
    """Solve the Stroh eigenvalue problem (line along Z).

    Parameters
    ----------
    C : (9, 9) np.ndarray
        Stiffness tensor in atomsk's 9×9 convention.

    Returns
    -------
    Pn : (3,) complex ndarray — eigenvalues (positive imag).
    A_kn : (3, 3) complex ndarray — eigenvectors.
    LHS : (6, 6) ndarray — left-hand side for D(n) linear system.
    """
    # ---------------------------------------------------------------
    # Step 1: Build c_ik(9, 3) — coefficients of the quadratic a_ik(P)
    #   a_ik(P) = c_ik(row,0) + c_ik(row,1)*P + c_ik(row,2)*P²
    #   row index = _idx(i,k)  for i,k ∈ {1,2,3}
    #   c_ik(row, 0) = C_{i1k1}              (constant)
    #   c_ik(row, 1) = C_{i1k2} + C_{i2k1}   (linear)
    #   c_ik(row, 2) = C_{i2k2}              (quadratic)
    # ---------------------------------------------------------------
    c_ik = np.zeros((9, 3))

    for i in (1, 2, 3):
        for k in (1, 2, 3):
            row = _idx(i, k)
            # Constant: C_{i1k1}
            c_ik[row, 0] = C[_idx(i, 1), _idx(k, 1)]
            # Linear: C_{i1k2} + C_{i2k1}
            c_ik[row, 1] = C[_idx(i, 1), _idx(k, 2)] + C[_idx(i, 2), _idx(k, 1)]
            # Quadratic: C_{i2k2}
            c_ik[row, 2] = C[_idx(i, 2), _idx(k, 2)]

    # ---------------------------------------------------------------
    # Step 2: 6th-degree characteristic polynomial  det(a_ik(P)) = 0
    # Each a_ik is quadratic; the determinant is 6th-degree.
    # Multiply the 3×3 determinant via convolution over permutations.
    # ---------------------------------------------------------------
    coeffs_3d = c_ik.reshape(3, 3, 3)  # (i, k, [c0,c1,c2])

    pol = np.zeros(7)  # pol[0]*P⁰ + ... + pol[6]*P⁶

    for perm in permutations([0, 1, 2]):
        # Sign of permutation
        inv = sum(1 for pi in range(3)
                  for pj in range(pi + 1, 3) if perm[pi] > perm[pj])
        sign = 1 if inv % 2 == 0 else -1

        p = np.convolve(
            np.convolve(coeffs_3d[0, perm[0]], coeffs_3d[1, perm[1]]),
            coeffs_3d[2, perm[2]],
        )
        pol[:len(p)] += sign * p

    # pol[0]=coeff of P⁰, …, pol[6]=coeff of P⁶
    pol = pol[:7]

    if abs(pol[6]) < 1e-30:
        raise RuntimeError(
            "Leading coefficient of Stroh polynomial is zero — "
            "degenerate or unstable elastic tensor."
        )

    # ---------------------------------------------------------------
    # Step 3: Find eigenvalues of the Stroh polynomial
    # For cubic/isotropic-like tensors the odd powers vanish;
    # np.roots on the 6th-degree polynomial is more stable than
    # the companion matrix eigenvalue method.
    # ---------------------------------------------------------------
    if abs(pol[6]) < 1e-30:
        raise RuntimeError(
            "Leading coefficient of Stroh polynomial is zero — "
            "degenerate or unstable elastic tensor."
        )

    # Normalise polynomial for numerical stability
    pol_norm = pol / pol[6]

    # Use np.roots on the full 6th-degree polynomial for stability.
    eigvals = np.roots(pol_norm)

    # Select 3 eigenvalues: force Im ≥ 0 (atomsk: picks every other
    # root from LAPACK's conjugate-pair output and uses DABS on imag).
    idx_sort = np.argsort(-np.abs(eigvals.imag))  # descending |imag|
    eigvals_sorted = eigvals[idx_sort]

    selected = []
    used = set()
    for i, ev in enumerate(eigvals_sorted):
        if i in used:
            continue
        found_pair = False
        for j in range(i + 1, len(eigvals_sorted)):
            if j in used:
                continue
            ev2 = eigvals_sorted[j]
            if (abs(ev.real - ev2.real) < 1e-10
                    and abs(ev.imag + ev2.imag) < 1e-10):
                # Conjugate pair: take the one with non-negative imag
                selected.append(ev if ev.imag >= 0 else ev2)
                used.add(i)
                used.add(j)
                found_pair = True
                break
        if not found_pair:
            selected.append(complex(ev.real, abs(ev.imag)))
            used.add(i)
        if len(selected) >= 3:
            break

    if len(selected) < 3:
        raise RuntimeError(
            f"Only {len(selected)} Stroh eigenvalues found "
            f"(need 3). Elastic tensor may be unstable."
        )
    Pn = np.array(selected[:3])

    # ---------------------------------------------------------------
    # Step 4: Eigenvectors A_k(n) via SVD nullspace of a_ik(Pn)
    # The subdeterminant method (Hirth & Lothe) fails for block-
    # diagonal matrices; SVD is more robust.
    # ---------------------------------------------------------------
    A_kn = np.zeros((3, 3), dtype=complex)

    for n in range(3):
        amat = np.zeros((3, 3), dtype=complex)
        for i2 in range(3):
            for k2 in range(3):
                row = i2 * 3 + k2
                amat[i2, k2] = (c_ik[row, 0]
                                + c_ik[row, 1] * Pn[n]
                                + c_ik[row, 2] * Pn[n] ** 2)

        # SVD nullspace — the right singular vector for the smallest
        # singular value is the eigenvector of a_ik(Pn).
        try:
            _, s, vh = np.linalg.svd(amat)
            vec = vh[2].conj()  # last row → nullspace
        except np.linalg.LinAlgError:
            # SVD may fail for nearly-singular complex matrices.
            # Fall back to subdeterminant method.
            A1 = amat[0, 1] * amat[1, 2] - amat[0, 2] * amat[1, 1]
            A2 = amat[0, 0] * amat[1, 2] - amat[0, 2] * amat[1, 0]
            A3 = amat[0, 0] * amat[1, 1] - amat[0, 1] * amat[1, 0]
            thr = 1e-12
            vec = np.zeros(3, dtype=complex)
            if abs(A3) > thr:
                vec = np.array([A1 / A3, -A2 / A3, 1.0 + 0.0j])
            elif abs(A1) > thr:
                vec = np.array([1.0 + 0.0j, -A2 / A1, A3 / A1])
            elif abs(A2) > thr:
                vec = np.array([-A1 / A2, 1.0 + 0.0j, -A3 / A2])
            else:
                vec = np.array([1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j])
        # Normalise so the largest component is 1
        imax = np.argmax(np.abs(vec))
        A_kn[:, n] = vec / vec[imax]

    # ---------------------------------------------------------------
    # Step 5: 6×6 real linear system for D(n)  (Hirth & Lothe 13-88/89)
    # ---------------------------------------------------------------
    P_im_sign = np.array([1.0 if Pn[m].imag >= 0 else -1.0 for m in range(3)])

    LHS = np.zeros((6, 6))
    for n in range(3):
        for k in range(3):
            # Eq. 13-88: Re[ ± Σ A_k(n) * D(n) ] = b_k
            LHS[k, n] = P_im_sign[n] * A_kn[k, n].real
            LHS[k, n + 3] = -P_im_sign[n] * A_kn[k, n].imag

            # Eq. 13-89: Re[ ± Σ B_{i2k}(n) * A_k(n) * D(n) ] = 0  (i=1,2,3)
            B_real = 0.0
            B_imag = 0.0
            for m in range(3):
                # B_{i2k}(n) = C_{i2k1} + C_{i2k2} * P_n
                # i index: we use i = k+1 (row index for the constraint)
                Br = (C[_idx(k + 1, 2), _idx(m + 1, 1)]
                      + C[_idx(k + 1, 2), _idx(m + 1, 2)] * Pn[n].real)
                Bi = C[_idx(k + 1, 2), _idx(m + 1, 2)] * Pn[n].imag
                B_real += Br * A_kn[m, n].real - Bi * A_kn[m, n].imag
                B_imag += Br * A_kn[m, n].imag + Bi * A_kn[m, n].real

            LHS[k + 3, n] = P_im_sign[n] * B_real
            LHS[k + 3, n + 3] = -P_im_sign[n] * B_imag

    return Pn, A_kn, LHS


# ---------------------------------------------------------------------------
# Displacement-field computation
# ---------------------------------------------------------------------------

def _displacement_vectors(
    x: np.ndarray,
    y: np.ndarray,
    burgers: np.ndarray,
    Pn: np.ndarray,
    A_kn: np.ndarray,
    LHS: np.ndarray,
) -> np.ndarray:
    """Compute anisotropic displacement at positions (x, y) in the
    plane perpendicular to the dislocation line (Z).

    Formula:
      u(k) = Re{ (-1/(2πi)) * Σ_n A_k(n) * D(n) * ln(x + P(n)*y) }

    Parameters
    ----------
    x, y : (N,) arrays — coordinates (Å) relative to core.
    burgers : (3,) array — Burgers vector (bx, by, bz) in local frame (Å).
    Pn, A_kn, LHS : from _solve_stroh.

    Returns
    -------
    disp : (N, 3) array — Cartesian displacement vectors (Å).
    """
    # Solve for D(n)
    RHS = np.zeros(6)
    RHS[:3] = burgers
    sol = np.linalg.solve(LHS, RHS)
    Dn = sol[:3] + 1j * sol[3:]  # complex D(n)

    N = len(x)
    disp = np.zeros((N, 3))

    prefactor = -0.5j / np.pi  # -1/(2πi)

    for n in range(3):
        log_arg = x + Pn[n] * y
        log_val = np.log(log_arg)

        for k in range(3):
            contrib = prefactor * A_kn[k, n] * Dn[n] * log_val
            disp[:, k] += contrib.real

    return disp


def anisotropic_displacement(
    cart_coords: np.ndarray,
    burgers_vector: np.ndarray,
    C_tensor: np.ndarray,
    dislocation_line: np.ndarray,
    slip_plane_normal: np.ndarray,
    core_position: np.ndarray = None,
) -> np.ndarray:
    """Compute the Stroh displacement field.

    The structure is virtually permuted so that the dislocation line
    aligns with Z, the slip-plane normal with Y, and the slip direction
    with X.  The displacement is computed in this local frame and
    permuted back to the lab frame.

    Parameters
    ----------
    cart_coords : (N, 3) np.ndarray — atom Cartesian coordinates (Å).
    burgers_vector : (3,) array — Burgers vector in lab frame (Å).
    C_tensor : (9, 9) np.ndarray — stiffness tensor in lab frame.
    dislocation_line : (3,) array — line direction (x/y/z).
    slip_plane_normal : (3,) array — slip-plane normal (x/y/z).
    core_position : (3,) array or None — core position (Å).

    Returns
    -------
    disp : (N, 3) np.ndarray — displacement vectors in lab frame (Å).
    """
    xi = np.asarray(dislocation_line, dtype=float)
    xi = xi / np.linalg.norm(xi)
    nv = np.asarray(slip_plane_normal, dtype=float)
    nv = nv / np.linalg.norm(nv)
    b = np.asarray(burgers_vector, dtype=float)
    core = (np.zeros(3) if core_position is None
            else np.asarray(core_position, dtype=float))

    # --- Axis permutation: lab → local (X=slip, Y=normal, Z=line) ---
    xi_idx = int(np.argmax(np.abs(xi)))
    n_idx = int(np.argmax(np.abs(nv)))
    a1_idx = 3 - xi_idx - n_idx  # remaining axis (atomsk convention)

    # perm_to_local[i] = lab axis for local axis i
    #    local 0 (X) ← lab a1_idx
    #    local 1 (Y) ← lab n_idx
    #    local 2 (Z) ← lab xi_idx
    perm_to_local = np.array([a1_idx, n_idx, xi_idx])
    # Inverse: perm_to_lab[i] = local axis for lab axis i
    perm_to_lab = np.argsort(perm_to_local)

    # Permute atom coordinates to local frame
    r_vec = cart_coords - core          # (N, 3) in lab frame
    r_local = r_vec[:, perm_to_local]   # permute: lab axis → local axis
    x_loc = r_local[:, 0]  # X = slip direction
    y_loc = r_local[:, 1]  # Y = slip plane normal

    # Permute Burgers vector
    b_local = b[perm_to_local]

    # Permute elastic tensor to local frame
    C_local = _permute_tensor_axes(C_tensor, perm_to_local)

    # Solve Stroh problem
    Pn, A_kn, LHS = _solve_stroh(C_local)

    # Compute displacement in local frame
    disp_local = _displacement_vectors(x_loc, y_loc, b_local, Pn, A_kn, LHS)

    # Permute back to lab frame
    disp_lab = disp_local[:, perm_to_lab]

    return disp_lab


def _permute_tensor_axes(C: np.ndarray,
                         perm_to_local: np.ndarray) -> np.ndarray:
    """Permute the 9×9 stiffness tensor to the local frame.

    The local frame maps local axis i to lab axis perm_to_local[i].
    We build a re-indexing array for the 9×9 tensor rows/cols.

    Parameters
    ----------
    C : (9, 9) np.ndarray — original stiffness tensor in lab frame.
    perm_to_local : (3,) int array
        Local axis i maps to lab axis perm_to_local[i].

    Returns
    -------
    (9, 9) np.ndarray — permuted tensor in local frame.
    """
    # Build the mapping: old_voigt(lab_a, lab_b) → new_voigt(local_a, local_b)
    # local_a → lab_a = perm_to_local[local_a-1] + 1
    map_old_to_new = np.zeros(9, dtype=int)
    for la in (1, 2, 3):
        for lb in (1, 2, 3):
            lab_a = perm_to_local[la - 1] + 1
            lab_b = perm_to_local[lb - 1] + 1
            old_idx = _idx(lab_a, lab_b)
            new_idx = _idx(la, lb)
            map_old_to_new[old_idx] = new_idx

    # Build the reverse: new_idx → old_idx
    map_new_to_old = np.zeros(9, dtype=int)
    for old, new in enumerate(map_old_to_new):
        map_new_to_old[new] = old

    C_perm = np.zeros((9, 9))
    for i in range(9):
        oi = map_new_to_old[i]
        for j in range(9):
            oj = map_new_to_old[j]
            C_perm[i, j] = C[oi, oj]

    return C_perm


def apply_aniso_dislocation(
    structure: Structure,
    burgers_vector: np.ndarray,
    C_tensor: np.ndarray,
    dislocation_line: np.ndarray,
    slip_plane_normal: np.ndarray,
    core_position: np.ndarray = None,
) -> Structure:
    """Apply an anisotropic dislocation displacement field to a structure."""
    stru = structure.copy()
    coords = stru.cart_coords

    disp = anisotropic_displacement(
        cart_coords=coords,
        burgers_vector=burgers_vector,
        C_tensor=C_tensor,
        dislocation_line=dislocation_line,
        slip_plane_normal=slip_plane_normal,
        core_position=core_position,
    )

    new_coords = coords + disp
    for i, site in enumerate(stru):
        site.coords = new_coords[i]

    logger.info(
        "Applied anisotropic dislocation: |b|=%.3f Å, max disp=%.3f Å",
        np.linalg.norm(burgers_vector),
        np.max(np.linalg.norm(disp, axis=1)),
    )

    return stru
