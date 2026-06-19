# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Robust structure I/O wrappers bridging ASE and pymatgen.

Philosophy:
  - **Reading & writing** goes through ASE (more formats, better for large
    structures and trajectory files).
  - **Processing** uses pymatgen (richer analysis toolkit).
  - Scripts that only handle a single structure should use
    :func:`read_single_structure`, which warns if the file contains
    multiple frames.
  - Scripts that need full trajectory support should use
    :func:`read_structures` with ``to_pymatgen=True``.
"""

import logging
from typing import Union, List, Optional

import numpy as np
from ase.io import write, read
from ase.atoms import Atoms
from ase.constraints import FixScaled, FixCartesian
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

logger = logging.getLogger(__name__)


# ===================================================================
#  Helper: bridge the FixScaled ↔ FixCartesian gap between
#  pymatgen and ASE (see module docstring for context).
# ===================================================================

def _extract_selective_dynamics(atoms: Atoms) -> list | None:
    """Convert ASE FixScaled constraints back to selective_dynamics.

    pymatgen's ``get_structure()`` only recognises ``FixAtoms`` and
    ``FixCartesian``, but ASE's VASP reader stores selective dynamics as
    ``FixScaled``.  This helper reads those constraints so the caller can
    re-attach them as a ``selective_dynamics`` site property.

    As a side effect, the ``FixScaled`` constraints are **removed** from
    *atoms* so that the downstream ``get_structure()`` call does not emit
    a spurious warning about unsupported constraint types.
    """
    n = len(atoms)
    sd = [[True, True, True] for _ in range(n)]       # default: all free
    remaining = []
    for c in atoms.constraints:
        if isinstance(c, FixScaled):
            for idx in c.index:
                sd[idx] = [(not m) for m in c.mask.tolist()]
        else:
            remaining.append(c)
    # Avoid pymatgen warning: "Only FixAtoms and FixCartesian is supported"
    if len(remaining) != len(atoms.constraints):
        atoms.constraints[:] = remaining
        return sd
    return None  # no FixScaled found, nothing to restore


def _normalise_selective_dynamics_constraints(atoms: Atoms) -> None:
    """Replace ``FixCartesian`` constraints (from pymatgen) with
    ``FixScaled`` constraints that ASE's VASP writer understands.

    Both classes share the same ``__init__(indices, mask)`` signature,
    and *mask* has identical semantics (``True`` = fixed).  The only
    mismatch is the class name that the writer checks for.
    """
    for c in list(atoms.constraints):
        if isinstance(c, FixCartesian):
            atoms.constraints.remove(c)
            atoms.constraints.append(FixScaled(c.index, c.mask))


# ===================================================================
# 1.  Generic multi-frame reader (for trajectory-aware scripts)
# ===================================================================

def read_structures(
    input_file: str,
    to_pymatgen: bool = False,
    fmt: Optional[str] = None,
    index: str = ":",
) -> Union[List[Atoms], Atoms, List[Structure], Structure]:
    """
    Read structure file(s) via ASE with optional pymatgen conversion.

    Parameters
    ----------
    input_file : str
        Path to the structure file.
    to_pymatgen : bool, optional
        If True, convert ASE Atoms to pymatgen Structure(s).
    fmt : str, optional
        Explicit file format. If None, ASE infers from extension.
    index : str, optional
        ASE frame selector. ``":"`` reads all frames, ``0`` reads the first.

    Returns
    -------
    Atoms, list[Atoms], Structure, or list[Structure]
        Depending on *to_pymatgen* and the number of frames.
    """
    try:
        data = read(input_file, index=index, format=fmt)
        is_single = not isinstance(data, list)
        atoms_list = [data] if is_single else data

        if not to_pymatgen:
            return data

        adaptor = AseAtomsAdaptor()
        structures = []
        for atoms in atoms_list:
            sd = _extract_selective_dynamics(atoms)
            stru = adaptor.get_structure(atoms)
            if sd is not None:
                stru.add_site_property("selective_dynamics", sd)
            structures.append(stru)
        return structures[0] if is_single else structures

    except Exception as exc:
        raise RuntimeError(
            f"\n[ERROR] Failed to read structure: '{input_file}'\n"
            "Possible reasons:\n"
            "  1. Unsupported or corrupted format\n"
            "  2. Missing file extension (e.g. .cif, .xyz, POSCAR)\n"
            "  3. Multi-frame file but wrong index setting\n"
            f"\nOriginal error:\n{exc}\n"
        ) from exc


# ===================================================================
# 2.  Single-structure reader (workhorse for most scripts)
# ===================================================================

def read_single_structure(
    input_file: str,
    fmt: Optional[str] = None,
) -> Structure:
    """
    Read a **single** pymatgen ``Structure`` via ASE.

    This is the primary entry point for scripts that operate on one
    structure at a time.  It reads through ASE (supporting all formats
    ASE understands), converts the result to pymatgen, and returns a
    ``Structure`` ready for further processing.

    If the file contains **more than one** frame (e.g. a trajectory),
    a warning is emitted and only the **first** frame is returned.
    Scripts that genuinely need every frame should use
    :func:`read_structures` with ``to_pymatgen=True`` instead.

    Parameters
    ----------
    input_file : str
        Path to the structure file.
    fmt : str, optional
        Explicit ASE format.  If ``None``, ASE infers from the suffix.

    Returns
    -------
    pymatgen.core.Structure
        The (first) structure from *input_file*.
    """
    try:
        data = read(input_file, index=":", format=fmt)
    except Exception as exc:
        raise RuntimeError(
            f"\n[ERROR] Failed to read structure: '{input_file}'\n"
            f"Supported formats include: vasp, xyz, cif, lammps-data, "
            f"extxyz, pdb, xsf, cube, ...\n"
            f"Original error:\n{exc}\n"
        ) from exc

    if isinstance(data, list):
        if len(data) > 1:
            logger.warning(
                "[structure_io] Found %d frames in '%s' — "
                "only the first frame will be processed.",
                len(data), input_file,
            )
        atoms = data[0]
    else:
        atoms = data

    adaptor = AseAtomsAdaptor()
    sd = _extract_selective_dynamics(atoms)
    stru = adaptor.get_structure(atoms)
    if sd is not None:
        stru.add_site_property("selective_dynamics", sd)
    return stru


# ===================================================================
# 3.  Generic writer
# ===================================================================

def write_structures(
    structures: Union[Structure, List[Structure]],
    output_file: str,
    to_ase: bool = False,
    fmt: Optional[str] = None,
    direct: Optional[bool] = None,
) -> None:
    """
    Write structure(s) to disk via ASE.

    Parameters
    ----------
    structures : Structure or list[Structure]
        Input pymatgen structure(s).
    output_file : str
        Output file path.
    to_ase : bool, optional
        If True, convert pymatgen Structure to ASE Atoms before writing.
        (Most scripts pass ``True`` because they process with pymatgen.)
    fmt : str, optional
        ASE output format (e.g. ``"vasp"``, ``"xyz"``, ``"lammps-data"``).
        If None, ASE infers from the file extension.
    direct : bool, optional
        Control coordinate type for VASP-format output:
        - ``True``  → fractional (direct) coordinates
        - ``False`` → Cartesian coordinates
        - ``None``  → defaults to ``True`` for VASP format, ignored for others
        (default: ``None``)
    """
    try:
        is_single = not isinstance(structures, list)
        struct_list = [structures] if is_single else structures

        if to_ase:
            adaptor = AseAtomsAdaptor()
            atoms_list = [adaptor.get_atoms(s) for s in struct_list]
            # pymatgen's get_atoms() creates FixCartesian constraints,
            # but ASE's VASP writer only recognises FixScaled.  Convert.
            for atoms in atoms_list:
                _normalise_selective_dynamics_constraints(atoms)
        else:
            atoms_list = [s for s in struct_list]

        # Resolve coordinate type for VASP format
        is_vasp = fmt == "vasp" or (fmt is None and output_file.lower().endswith(("POSCAR", ".vasp")))
        write_kwargs = {}
        if is_vasp:
            write_kwargs["direct"] = True if direct is None else direct

        if is_single:
            write(output_file, atoms_list[0], format=fmt, **write_kwargs)
        else:
            write(output_file, atoms_list, format=fmt, **write_kwargs)

    except Exception as exc:
        raise RuntimeError(
            f"\n[ERROR] Failed to write file: '{output_file}'\n"
            "Possible reasons:\n"
            "  1. Unsupported output format\n"
            "  2. Invalid pymatgen Structure object\n"
            "  3. Multi-frame write not supported by this format\n"
            f"\nOriginal error:\n{exc}\n"
        ) from exc
