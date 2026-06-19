# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Interactive command-line menu for MaterialsCalculationTool (MCT).

Provides a hierarchical menu system that dispatches to individual
scripts in the ``scripts/`` directory or executes batch runs defined
in ``input.in``.
"""

import cmd
import os
import subprocess
import sys
import logging
import importlib.util
from typing import Dict, Callable
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from core import run_function

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

logo = r"""
  __  __   ____  _______
 |  \/  | / ___||___ ___|
 | |\/| || |       | |
 | |  | || |___    | |
 |_|  |_| \____|   |_|
 MaterialsCalculationTool
"""


def safe_execute(func):
    """Decorator that logs full traceback for exceptions but does not intercept Ctrl+C."""
    def wrapper(self, *args, **kwargs):
        try:
            return func(self, *args, **kwargs)
        except Exception:
            logger.error("Execution error in %s:", func.__name__, exc_info=True)
    return wrapper


def print_menu(title: str, items: Dict[str, str]):
    logger.info(logo)
    logger.info(title)
    for key, value in items.items():
        logger.info("%s) %s", key, value)
    logger.info("q) Quit\n")


class ToolMenu(cmd.Cmd):
    prompt = "> "

    def __init__(self):
        super().__init__()
        self.menu_stack = []
        self.current_menu = "main"
        self.option_map: Dict[str, tuple] = {}
        self.all_actions: Dict[str, Callable] = {}

        def _task(opt: str, desc: str, script: str, func: str):
            self.option_map[opt] = (script, func)
            action = lambda sp=script, fn=func: self.run_task(sp, fn)
            self.all_actions[opt] = action
            return (desc, action)

        self.menus = {
            "main": {
                "title": "======= Main Menu =======",
                "options": {
                    "1": ("Generate Input File", lambda: self.switch_menu("generate_input")),
                    "2": ("Basic Function", lambda: self.switch_menu("basic_function")),
                    "3": ("Structure Editor", lambda: self.switch_menu("structure_editor")),
                    "4": ("Advanced Structure Models", lambda: self.switch_menu("advance_models")),
                    "5": ("Post Processing", lambda: self.switch_menu("post_processing")),
                    "a": ("Execute all Run sections", self.execute_all_sections),
                    "r": ("Execute specific section(s)", self.execute_special_section),
                }
            },

            "generate_input": {
                "title": "======= Generate Input File =======",
                "options": {
                    "11": _task("11", "Run section", "RUN/Run.py", "GenerateInputFile"),
                    "12": ("Basic Function Input", lambda: self.switch_menu("gi_basic")),
                    "13": ("Structure Editor Input", lambda: self.switch_menu("gi_structure")),
                    "14": ("Advanced Models Input", lambda: self.switch_menu("gi_advance")),
                    "15": ("Post Processing Input", lambda: self.switch_menu("gi_post")),
                    "0": ("Back to main menu", self.back_to_previous_menu),
                }
            },

            "gi_basic": {
                "title": "======= Basic Function Input =======",
                "options": {
                    "1201": _task("1201", "Compute area & volume", "BF/ComputeAreaVolume.py", "GenerateInputFile"),
                    "1202": _task("1202", "Identify atom layers", "BF/IdentifyAtomLayers.py", "GenerateInputFile"),
                    "1203": _task("1203", "Deal .dat file", "BF/DealDatFile.py", "GenerateInputFile"),
                    "1204": _task("1204", "Xyz -> Poscar", "BF/XyzPoscar.py", "GenerateInputFile"),
                    "1205": _task("1205", "Search Interface Match", "BF/SearchInterfaceMatch.py", "GenerateInputFile"),
                    "1206": _task("1206", "Structure Format Convert", "BF/FormatConvert.py", "GenerateInputFile"),
                    "1207": _task("1207", "Search Orthogonal AB Plane", "BF/SearchOrthogonalABPlane.py", "GenerateInputFile"),
                    "1208": _task("1208", "Get Nep Train Set From Vasp", "BF/NepTrainSetFromVasp.py", "GenerateInputFile"),
                    "1209": _task("1209", "Get Atom Displacement", "BF/AtomDisplacement.py", "GenerateInputFile"),
                    "1210": _task("1210", "Get Lower Triangular Structure", "BF/GetLowerTriangularStru.py", "GenerateInputFile"),
                    "1211": _task("1211", "Convert Coordinates For Vasp", "BF/ConvertCoordinatesForVasp.py", "GenerateInputFile"),
                    "1212": _task("1212", "Detect Overlap", "BF/DetectOverlap.py", "GenerateInputFile"),
                    "0": ("Back", self.back_to_previous_menu),
                }
            },

            "gi_structure": {
                "title": "======= Structure Editor Input =======",
                "options": {
                    "1301": _task("1301", "Surface", "SE/Surface.py", "GenerateInputFile"),
                    "1302": _task("1302", "Make supercell", "SE/SuperCell.py", "GenerateInputFile"),
                    "1303": _task("1303", "Cut cell", "SE/CutCell.py", "GenerateInputFile"),
                    "1304": _task("1304", "Move atoms", "SE/MoveAtoms.py", "GenerateInputFile"),
                    "1305": _task("1305", "Stacking Interface", "SE/StackingInterface.py", "GenerateInputFile"),
                    "1306": _task("1306", "Rotate Structure", "SE/RotateStructure.py", "GenerateInputFile"),
                    "1307": _task("1307", "Fix Atoms", "SE/FixAtoms.py", "GenerateInputFile"),
                    "1308": _task("1308", "Swap Axes", "SE/SwapAxes.py", "GenerateInputFile"),
                    "1309": _task("1309", "Add Specified Atom", "SE/AddSpecifiedAtom.py", "GenerateInputFile"),
                    "1310": _task("1310", "Add Vacuum Layer", "SE/AddVacuumLayer.py", "GenerateInputFile"),
                    "1311": _task("1311", "Delete Atoms", "SE/DeleteAtoms.py", "GenerateInputFile"),
                    "1312": _task("1312", "Replace Specified Atom", "SE/ReplaceSpecifiedAtom.py", "GenerateInputFile"),
                    "1313": _task("1313", "Insert Isotropic Dislocation", "SE/IsotropicDislocation.py", "GenerateInputFile"),
                    "1314": _task("1314", "Apply Strain", "SE/ApplyStrain.py", "GenerateInputFile"),
                    "1315": _task("1315", "Deform Cell", "SE/DeformCell.py", "GenerateInputFile"),
                    "1316": _task("1316", "Merge Atoms", "SE/MergeAtoms.py", "GenerateInputFile"),
                    "0": ("Back", self.back_to_previous_menu),
                }
            },

            "gi_advance": {
                "title": "======= Advanced Models Input =======",
                "options": {
                    "1401": _task("1401", "Stacking fault structures", "AS/StackingFault.py", "GenerateInputFile"),
                    "1402": _task("1402", "Eos", "AS/Eos.py", "GenerateInputFile"),
                    "1403": _task("1403", "Perturbed structures", "AS/CrystalPerturber.py", "GenerateInputFile"),
                    "1404": _task("1404", "Elastic structures", "AS/Elasticity.py", "GenerateInputFile"),
                    "1405": _task("1405", "Replace Random Atoms", "AS/ReplaceRandomAtoms.py", "GenerateInputFile"),
                    "1406": _task("1406", "Gamma Surface", "AS/GammaSurface.py", "GenerateInputFile"),
                    "1407": _task("1407", "Crystal Interstitial Builder", "AS/CrystalInterstitialBuilder.py", "GenerateInputFile"),
                    "1408": _task("1408", "Replace Equivalent Atoms", "AS/ReplaceEquivalentAtoms.py", "GenerateInputFile"),
                    "0": ("Back", self.back_to_previous_menu),
                }
            },

            "gi_post": {
                "title": "======= Post Processing Input =======",
                "options": {
                    "1501": _task("1501", "Post-processing EOS", "PP/EosPost.py", "GenerateInputFile"),
                    "1502": _task("1502", "Post-processing Elastic", "PP/ElasticPost.py", "GenerateInputFile"),
                    "1503": _task("1503", "Post-processing Stacking Fault", "PP/StackingFaultPost.py", "GenerateInputFile"),
                    "1504": _task("1504", "Post-processing Gamma Surface", "PP/GammaSurfacePost.py", "GenerateInputFile"),
                    "0": ("Back", self.back_to_previous_menu),
                }
            },

            "basic_function": {
                "title": "======= Basic Function =======",
                "options": {
                    "201": _task("201", "Compute area & volume", "BF/ComputeAreaVolume.py", "InteractiveInterface"),
                    "202": _task("202", "Identify atom layers", "BF/IdentifyAtomLayers.py", "InteractiveInterface"),
                    "203": _task("203", "Deal .dat file", "BF/DealDatFile.py", "InteractiveInterface"),
                    "204": _task("204", "Xyz -> Poscar", "BF/XyzPoscar.py", "InteractiveInterface"),
                    "205": _task("205", "Search Interface Match", "BF/SearchInterfaceMatch.py", "InteractiveInterface"),
                    "206": _task("206", "Structure Format Convert", "BF/FormatConvert.py", "InteractiveInterface"),
                    "207": _task("207", "Search Orthogonal AB Plane", "BF/SearchOrthogonalABPlane.py", "InteractiveInterface"),
                    "208": _task("208", "Get Nep Train Set From Vasp", "BF/NepTrainSetFromVasp.py", "InteractiveInterface"),
                    "209": _task("209", "Get Atom Displacement", "BF/AtomDisplacement.py", "InteractiveInterface"),
                    "210": _task("210", "Get Lower Triangular Structure", "BF/GetLowerTriangularStru.py", "InteractiveInterface"),
                    "211": _task("211", "Convert Coordinates For Vasp", "BF/ConvertCoordinatesForVasp.py", "InteractiveInterface"),
                    "212": _task("212", "Detect Overlap", "BF/DetectOverlap.py", "InteractiveInterface"),
                    "0": ("Back to main menu", self.back_to_previous_menu),
                }
            },

            "structure_editor": {
                "title": "======= Structure Editor =======",
                "options": {
                    "301": _task("301", "Surface", "SE/Surface.py", "InteractiveInterface"),
                    "302": _task("302", "Make supercell", "SE/SuperCell.py", "InteractiveInterface"),
                    "303": _task("303", "Cut cell", "SE/CutCell.py", "InteractiveInterface"),
                    "304": _task("304", "Move atoms", "SE/MoveAtoms.py", "InteractiveInterface"),
                    "305": _task("305", "Stacking Interface", "SE/StackingInterface.py", "InteractiveInterface"),
                    "306": _task("306", "Rotate Structure", "SE/RotateStructure.py", "InteractiveInterface"),
                    "307": _task("307", "Fix Atoms", "SE/FixAtoms.py", "InteractiveInterface"),
                    "308": _task("308", "Swap Axes", "SE/SwapAxes.py", "InteractiveInterface"),
                    "309": _task("309", "Add Specified Atom", "SE/AddSpecifiedAtom.py", "InteractiveInterface"),
                    "310": _task("310", "Add Vacuum Layer", "SE/AddVacuumLayer.py", "InteractiveInterface"),
                    "311": _task("311", "Delete Atoms", "SE/DeleteAtoms.py", "InteractiveInterface"),
                    "312": _task("312", "Replace Specified Atom", "SE/ReplaceSpecifiedAtom.py", "InteractiveInterface"),
                    "313": _task("313", "Insert Isotropic Dislocation", "SE/IsotropicDislocation.py", "InteractiveInterface"),
                    "314": _task("314", "Apply Strain", "SE/ApplyStrain.py", "InteractiveInterface"),
                    "315": _task("315", "Deform Cell", "SE/DeformCell.py", "InteractiveInterface"),
                    "316": _task("316", "Merge Atoms", "SE/MergeAtoms.py", "InteractiveInterface"),
                    "0": ("Back to main menu", self.back_to_previous_menu),
                }
            },

            "advance_models": {
                "title": "======= Advanced Structure Models =======",
                "options": {
                    "401": _task("401", "Stacking fault structures", "AS/StackingFault.py", "InteractiveInterface"),
                    "402": _task("402", "Eos", "AS/Eos.py", "InteractiveInterface"),
                    "403": _task("403", "Perturbed structures", "AS/CrystalPerturber.py", "InteractiveInterface"),
                    "404": _task("404", "Elastic structures", "AS/Elasticity.py", "InteractiveInterface"),
                    "405": _task("405", "Replace Random Atoms", "AS/ReplaceRandomAtoms.py", "InteractiveInterface"),
                    "406": _task("406", "Gamma Surface", "AS/GammaSurface.py", "InteractiveInterface"),
                    "407": _task("407", "Crystal Interstitial Builder", "AS/CrystalInterstitialBuilder.py", "InteractiveInterface"),
                    "408": _task("408", "Replace Equivalent Atoms", "AS/ReplaceEquivalentAtoms.py", "InteractiveInterface"),
                    "0": ("Back to main menu", self.back_to_previous_menu),
                }
            },

            "post_processing": {
                "title": "======= Post Processing =======",
                "options": {
                    "501": _task("501", "Post-processing EOS", "PP/EosPost.py", "InteractiveInterface"),
                    "502": _task("502", "Post-processing Elastic", "PP/ElasticPost.py", "InteractiveInterface"),
                    "503": _task("503", "Post-processing Stacking Fault", "PP/StackingFaultPost.py", "InteractiveInterface"),
                    "504": _task("504", "Post-processing Gamma Surface", "PP/GammaSurfacePost.py", "InteractiveInterface"),
                    "0": ("Back to main menu", self.back_to_previous_menu),
                }
            }
        }

    # ------------------------------------------------------------------
    # Menu display
    # ------------------------------------------------------------------

    def preloop(self):
        self.display_menu()

    def display_menu(self):
        menu = self.menus[self.current_menu]
        items = {k: v[0] for k, v in menu["options"].items()}
        print_menu(menu["title"], items)

    def get_current_actions(self) -> Dict[str, Callable]:
        return {k: v[1] for k, v in self.menus[self.current_menu]["options"].items()}

    # ------------------------------------------------------------------
    # Command dispatch
    # ------------------------------------------------------------------

    def default(self, line: str):
        actions = self.get_current_actions()
        if line in actions:
            actions[line]()
        elif line in self.all_actions:
            self.all_actions[line]()
        elif line == "q":
            return self.do_q(line)
        else:
            logger.info("Invalid option '%s'!\n", line)

    def emptyline(self):
        self.display_menu()

    def do_q(self, arg):
        logger.info("Exiting program...")
        return True

    def do_clear(self, arg):
        subprocess.run(["clear"] if os.name != "nt" else ["cls"], check=False)
        self.display_menu()

    # ------------------------------------------------------------------
    # Menu navigation
    # ------------------------------------------------------------------

    def switch_menu(self, name: str):
        self.menu_stack.append(self.current_menu)
        self.current_menu = name
        self.display_menu()

    def back_to_previous_menu(self, arg=None):
        if self.menu_stack:
            self.current_menu = self.menu_stack.pop()
        else:
            self.current_menu = "main"
        self.display_menu()

    # ------------------------------------------------------------------
    # Task execution
    # ------------------------------------------------------------------

    @safe_execute
    def run_task(self, script_path: str, func_name: str):
        logger.info("Running %s -> %s", script_path, func_name)
        run_function.RunFunction(script_path, func_name)

    @safe_execute
    def run_assign(self, option: str, args: list[str]):
        if option not in self.option_map:
            logger.error("Unknown option: %s", option)
            return

        script_path, _ = self.option_map[option]
        script_abs_path = (_PROJECT_ROOT / "scripts" / script_path).resolve()
        fun_name = Path(script_path).stem
        module_name = "SingleRun"

        spec = importlib.util.spec_from_file_location(module_name, script_abs_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        func = getattr(module, module_name, None)
        if not callable(func):
            raise AttributeError(f"'{fun_name}' does not support command-line execution")
        logger.info("Running %s with args: %s", script_path, args)
        func(args)

    @safe_execute
    def execute_all_sections(self, arg=None):
        run_function.execute_all_run_sections()

    @safe_execute
    def execute_special_section(self, arg=None):
        if arg:
            sections = arg.strip().split()
            run_function.execute_special_section(specify_run_sections=sections)
        else:
            run_function.execute_special_section()


if __name__ == "__main__":
    ToolMenu().cmdloop()
