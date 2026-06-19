# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import logging
import numpy as np
from utils import basic_tools, composite_tools, structure_io, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "BF/IdentifyAtomLayers",
    "input_structure": "POSCAR",
    "frac_coord": "True",
    "direction": "z",
    "tolerance": "0.3"
}

def IdentifyAtomLayers(params_dict = None):
    """
    Identify atomic layers along a given direction.

    Parameters
    ----------
    structure : pymatgen.core.Structure
        Input structure
    direction : str
        Direction to detect layers: 'x', 'y', or 'z'
    tolerance : float
        Distance tolerance (Å if Cartesian, fractional if use_fractional=True)
    frac_coord : bool
        Whether to use fractional coordinates
    Returns
    -------
    dict
        {
            "num_layers": int,
            "layers": List[List[int]],
            "layer_positions": List[float]
        }
    """

    params_dict = basic_tools.merge_default_parameters(params_dict,DEFAULT_PARAMS)
    params_dict = composite_tools.format_parameters(params_dict)

    logger.info(output_utils.SEP)
    logger.info("IdentifyAtomLayers started")

    try:
        stru = structure_io.read_single_structure(params_dict["input_structure"])
        axis_map = {"x": 0, "y": 1, "z": 2}
        axis = axis_map[params_dict["direction"].lower()]

        # Extract coordinates
        if params_dict["frac_coord"]:
            coords = np.array([site.frac_coords[axis] for site in stru])
        else:
            coords = np.array([site.coords[axis] for site in stru])

        # Sort atoms by coordinate
        sorted_indices = np.argsort(coords)  # np.argsort returns indices in ascending order
        sorted_coords = coords[sorted_indices]

        layers = []
        current_layer = [sorted_indices[0]]
        current_ref = sorted_coords[0]

        for idx, coord in zip(sorted_indices[1:], sorted_coords[1:]):
            if abs(coord - current_ref) <= params_dict["tolerance"]:
                current_layer.append(idx)
            else:
                layers.append(current_layer)
                current_layer = [idx]
                current_ref = coord
        layers.append(current_layer)
        # Compute average position of each layer
        layer_positions = [
            np.mean([coords[i] for i in layer]) for layer in layers
        ]
        logger.info(f"Number of layers: {len(layers)}, Layer positions: {layer_positions}")
        logger.info("IdentifyAtomLayers done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("IdentifyAtomLayers failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    IdentifyAtomLayers(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure direction", args
    )
    IdentifyAtomLayers(params)
