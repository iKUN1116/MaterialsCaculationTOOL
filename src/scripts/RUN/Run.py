# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import sys
import logging
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, math_tools, output_utils

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "function": "Run",
    "include": "0",
    "var a": "[0,1,2]"
}

def GenerateInputFile():
    logger.info(output_utils.SEP)
    logger.info("Generating default input file...")
    composite_tools.generate_input_file(DEFAULT_PARAMS)
    logger.info(output_utils.SEP)
