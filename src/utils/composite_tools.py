# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Higher-level utilities: input-file generation, interactive parameter
collection, batch formatting, and common structure manipulations.
"""

from pathlib import Path
from copy import deepcopy
import random
import logging
import numpy as np
from typing import Dict, Any, List, Optional, Union

from pymatgen.core import Structure, Lattice

from . import basic_tools

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Input-file generation
# ---------------------------------------------------------------------------


def generate_input_file(default_params: Dict[str, Any]) -> None:
    """
    Append a new input section to ``input.in``.

    The section name is the smallest unused positive integer.
    """
    try:
        existing_sections = basic_tools.load_config_names()

        new_section_id = 1
        existing_set = set(existing_sections)
        while str(new_section_id) in existing_set:
            new_section_id += 1
        new_section = str(new_section_id)

        config_section = {"section": new_section, "data": default_params.copy()}
        basic_tools.save_config_section(config_section, Path("input.in"))

        logger.info("New input section created: [%s]", new_section)
    except Exception as exc:
        logger.exception("Failed to generate input file: %s", exc)


# ---------------------------------------------------------------------------
# Interactive UI
# ---------------------------------------------------------------------------


def interactive_parameter_input(
    default_params: Dict[str, Any],
    allowed_params: Optional[Union[Dict[str, Any], List[str], str]] = None,
) -> Dict[str, Any]:
    """
    Interactively prompt for each parameter in *default_params*.

    Parameters
    ----------
    default_params : dict
        Dictionary whose keys are parameter names and values are defaults.
    allowed_params : dict, list, str, or None
        Parameters to prompt for.  If None, all keys from *default_params*
        (except ``"function"``) are used.  A dict iterates over its keys; a
        string is split on whitespace.

    Returns
    -------
    dict
        Dictionary with updated values.
    """
    params = deepcopy(default_params)
    params.pop("function", None)

    if allowed_params is None:
        param_names = list(params.keys())
    elif isinstance(allowed_params, dict):
        param_names = [k for k in allowed_params if k != "function"]
    elif isinstance(allowed_params, str):
        param_names = allowed_params.split()
    else:
        param_names = list(allowed_params)

    for name in param_names:
        default_val = params[name]
        hint = f"Enter value for '{name}' [default: {default_val}]: "
        user_input = basic_tools.interactive_input(hint)
        if user_input:
            params[name] = " ".join(user_input)
        else:
            params[name] = default_val
            logger.info("Using default: %s", default_val)

    return params


def single_run(
    default_params: Dict[str, Any],
    input_params: List[str],
    allowed_params: Optional[Union[str, List[str]]] = None,
) -> Dict[str, Any]:
    """
    Non-interactive parameter population from command-line tokens.

    Parameters
    ----------
    default_params : dict
        Full default parameter dictionary.
    input_params : list of str
        Token list supplied from the command line.
    allowed_params : str, list of str, or None
        Parameter names to populate.  A string is split on whitespace.
        If None, all keys from *default_params* (except ``"function"``)
        are used.

    Returns
    -------
    dict
        Updated parameter dictionary.
    """
    params = deepcopy(default_params)
    params.pop("function", None)

    if allowed_params is None:
        allowed_list = list(params.keys())
    elif isinstance(allowed_params, str):
        allowed_list = allowed_params.split()
    else:
        allowed_list = list(allowed_params)

    if len(allowed_list) != len(input_params):
        logger.info("Incomplete input information")
        logger.info("Please Input %s", ' '.join(allowed_list))
    else:
        for i in range(len(allowed_list)):
            params[allowed_list[i]] = input_params[i]
    return params


# ---------------------------------------------------------------------------
# Parameter batch formatting
# ---------------------------------------------------------------------------


def format_parameters(params_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply ``parse_parameter_value`` to every value in *params_dict*.

    The ``"section"`` key is skipped.
    """
    for key, value in params_dict.items():
        if key != "section":
            params_dict[key] = basic_tools.parse_parameter_value(value)
    return params_dict


# ---------------------------------------------------------------------------
# Structure manipulation
# ---------------------------------------------------------------------------


def enforce_positive_basis(structure: Structure) -> Structure:
    """
    Enforce that each lattice vector points toward positive direction
    of its dominant Cartesian axis.  This is a *proper* transformation
    (fractional coordinates are adjusted accordingly), so chirality is
    strictly preserved.

    Unlike :func:`rotate_to_lower_triangular`, no rigid-body rotation is
    applied — only per-axis sign flips when needed.
    """
    lattice = structure.lattice.matrix.copy()
    frac = structure.frac_coords.copy()
    cart_axes = np.eye(3)

    flips = [False, False, False]

    for i in range(3):
        v = lattice[i]
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-12:
            continue

        cosines = np.dot(cart_axes, v) / v_norm
        main_axis = np.argmax(np.abs(cosines))

        if cosines[main_axis] < 0:
            lattice[i] *= -1
            frac[:, i] = 1.0 - frac[:, i]
            flips[i] = True

    if any(flips):
        logger.info(
            "Positive basis enforced (per-axis): "
            f"{['flip' if f else 'keep' for f in flips]}"
        )

    return Structure(
        Lattice(lattice),
        [s.species for s in structure],
        frac,
        coords_are_cartesian=False,
        site_properties=structure.site_properties,
    )


def rotate_to_lower_triangular(structure: Structure) -> Structure:
    """
    Rigidly rotate a structure so that its lattice becomes lower-triangular.

    Target convention::

        a = (a, 0, 0)
        b = (bx, by, 0)
        c = (cx, cy, cz)

    No strain is introduced; only a pure rotation is applied.
    """
    from . import math_tools

    stru = structure.copy()

    a, b, c = stru.lattice.abc
    alpha, beta, gamma = stru.lattice.angles
    lat = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    stru = Structure(lat, stru.species, stru.frac_coords, coords_are_cartesian=False)

    lat_matrix = np.array(stru.lattice.matrix)
    if np.linalg.det(lat_matrix) < 0:
        lat_matrix[2] *= -1.0
        stru = Structure(
            lat_matrix, stru.species, stru.frac_coords, coords_are_cartesian=False
        )

    # Align a-vector to x-axis
    a_vec = stru.lattice.matrix[0]
    target_x = np.array([1.0, 0.0, 0.0])
    stru = math_tools.rotate_align_vector(
        structure=stru, vec_from=a_vec, vec_to=target_x
    )

    # Rotate b into xy-plane
    b_vec = stru.lattice.matrix[1]
    b_proj = b_vec.copy()
    b_proj[0] = 0.0
    b_proj_y = b_vec.copy()
    b_proj_y[0] = 0.0
    b_proj_y[2] = 0.0

    stru = math_tools.rotate_align_vector(
        structure=stru, vec_from=b_proj, vec_to=b_proj_y
    )

    if stru.lattice.matrix[0][0] < 0:
        stru.make_supercell(np.array([-1, -1, 1]))

    if stru.lattice.matrix[2][2] < 0:
        stru.make_supercell(np.array([1, -1, -1]))

    return stru


def identify_atom_layers(
    structure: Structure,
    axis: int,
    tol: float,
    indices: List[int],
) -> List[float]:
    """
    Identify atomic layers along a fractional coordinate axis.

    Atoms are grouped when their fractional coordinate along *axis*
    differs by less than *tol*. The centre position of each requested
    layer is returned.

    Parameters
    ----------
    structure : Structure
        Input pymatgen Structure.
    axis : int
        Axis index (0=x, 1=y, 2=z).
    tol : float
        Grouping tolerance in fractional coordinates.
    indices : list of int
        1-based layer indices. Negative values count from the end
        (e.g. -1 is the last layer).

    Returns
    -------
    List[float]
        Fractional heights of the requested layers.
    """
    if not isinstance(indices, list):
        indices = [indices]

    coords = np.array([site.frac_coords[axis] for site in structure])
    order = np.argsort(coords)
    coords_sorted = coords[order]

    layers = [[order[0]]]
    ref = coords_sorted[0]

    for idx, coord in zip(order[1:], coords_sorted[1:]):
        if abs(coord - ref) <= tol:
            layers[-1].append(idx)
        else:
            layers.append([idx])
            ref = coord

    layer_centers = [np.mean(coords[layer]) for layer in layers]

    result = []
    for i in indices:
        if 0 < i <= len(layer_centers):
            result.append(layer_centers[i - 1])
        elif -len(layer_centers) <= i < 0:
            result.append(layer_centers[i + len(layer_centers)])
        elif i == 0:
            result.append(0.0)

    return result
