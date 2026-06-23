#!/usr/bin/env python3
# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

import os
import re
import logging
from pathlib import Path
from typing import Dict, Any

import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils import basic_tools, composite_tools, output_utils

# ----------------------------------------
# Logger
# ----------------------------------------
logger = logging.getLogger(__name__)

# ----------------------------------------
# Default parameters
# ----------------------------------------
DEFAULT_PARAMS = {
    "function": "BF/NepTrainSetFromVasp",
    "input_structure": "OUTCAR",
    "shifted_energy": 0.0,
    "get_viri": "True",
    "step": 0,
    "output": "NEP-dataset.xyz"
}

# ----------------------------------------
# Helper functions
# ----------------------------------------
def extract_lines_with_pattern(pattern: str, lines: list):
    return [i for i, line in enumerate(lines, 1) if re.search(pattern, line)]

def parse_lattice(temp_text: str) -> str:
    """Extract direct lattice vectors"""
    match = re.search(
        r"VOLUME and BASIS-vectors are now.*?\n((?:.*\n){7})",
        temp_text
    )
    if match:
        block = match.group(1)
        lines = block.strip().split("\n")
        lattice_lines = lines[4:7]
        return " ".join(" ".join(line.split()[:3]) for line in lattice_lines)
    return ""

def parse_energy(temp_text: str, num_atoms: int, isol_ener: float) -> float:
    matches = re.findall(r"free  energy   TOTEN\s+=\s+([-\d\.]+)", temp_text)
    if matches:
        return float(matches[-1]) - num_atoms * isol_ener
    return 0.0

def parse_virial(temp_text: str) -> str:
    match = re.search(r"FORCE on cell =-STRESS.*?Total\s+(.*)", temp_text, re.S)
    if match:
        parts = match.group(1).split()
        return f"{parts[0]} {parts[3]} {parts[5]} {parts[3]} {parts[1]} {parts[4]} {parts[5]} {parts[4]} {parts[2]}"
    return ""

def extract_forces(temp_lines: list, num_atoms: int) -> list:
    for idx, line in enumerate(temp_lines):
        if "TOTAL-FORCE (eV/Angst)" in line:
            return temp_lines[idx+2: idx+2+num_atoms]
    return []

def parse_ion_symbols(lines: list) -> list:
    symbols = []
    seen = set()
    for line in lines:
        if "POTCAR:" in line:
            sym = line.split()[2].split("_")[0]
            if sym not in seen:
                symbols.append(sym)
                seen.add(sym)
    return symbols

def parse_ion_numbers(lines: list) -> list:
    # Take the LAST "ions per type" — corresponds to the final (converged) ionic step
    last_match = None
    for line in lines:
        if "ions per type" in line:
            last_match = line
    if last_match:
        return list(map(int, last_match.split("=")[1].split()))
    return []

def parse_total_atoms(lines: list) -> int:
    for line in lines:
        if "number of ions" in line:
            return int(line.split()[11])
    return 0

def safe_relative_path(file_path, base_path):

    file_path = Path(file_path).resolve()
    base_path = Path(base_path).resolve()

    try:
        return file_path.relative_to(base_path)
    except ValueError:
        # Walk up from base_path toward root to find common ancestor
        for ancestor in [base_path] + list(base_path.parents):
            try:
                return file_path.relative_to(ancestor)
            except ValueError:
                continue
        return file_path.name

def check_convergence(text: str) -> bool:
    NSW_match = re.search(r"NSW\s*=\s*(\d+)\s+number of steps for IOM", text)
    NSW = int(NSW_match.group(1)) if NSW_match else 0
    if NSW != 0:
        return True
    NELM_match = re.search(r"NELM\s*=\s*(\d+).*?#\s*of ELM steps", text)
    NELM = int(NELM_match.group(1)) if NELM_match else 0
    actual_steps = len(re.findall(r"Iteration", text))
    if "aborting loop because EDIFF is reached" in text:
        return actual_steps < NELM
    return False

# ----------------------------------------
# Main function
# ----------------------------------------
def NepTrainSetFromVasp(params_dict: Dict[str, Any] = None) -> None:
    params = basic_tools.merge_default_parameters(params_dict, DEFAULT_PARAMS)
    params = composite_tools.format_parameters(params)

    logger.info(output_utils.SEP)
    logger.info("NepTrainSetFromVasp started")

    try:
        allpaths = params["input_structure"]
        if not isinstance(params["input_structure"], list):
            allpaths = [params["input_structure"]]
        read_paths = [Path(p).resolve() for p in allpaths]
        outcar_files = []

        for path in read_paths:
            if path.is_file():
                # Single file
                if path.name.strip() == "OUTCAR":
                   outcar_files.append(path)
                else:
                   raise ValueError("Input file is not OUTCAR")
            elif path.is_dir():
                # Recursive directory search
                found = list(path.rglob("OUTCAR"))
                if not found:
                    raise FileNotFoundError(f"No OUTCAR found in directory {path}")
                outcar_files.extend(found)
            else:
                raise ValueError("Invalid input path")

        output_path = Path(params["output"]).resolve()
        step = params["step"]

        # prepare output directory
        basic_tools.ensure_directory(output_path, True)
        if output_path.exists():
            output_path.unlink()

        error_file = output_path.parent / "non_converged_files.txt"
        # find OUTCAR files
        total_outcar = len(outcar_files)
        logger.info(f"Found {total_outcar} OUTCAR files")

        isol_ener = float(params["shifted_energy"])
        viri_logi = 1 if params["get_viri"] else 0

        converged = []          # (file, lines) — content cached for reuse
        non_converged_files = []

        # ------------------ CHECK CONVERGENCE (read once, cache content) ------------------
        logger.info("Checking convergence of OUTCARs ...")
        for file in outcar_files:
            text = file.read_text(errors="ignore")
            if check_convergence(text):
                converged.append((file, text.splitlines()))
            else:
                non_converged_files.append(file)

        # ------------------ SUMMARY ------------------
        logger.info(f"Total OUTCAR files: {total_outcar}")
        logger.info(f"Converged OUTCAR files: {len(converged)}")
        logger.info(f"Non-converged OUTCAR files: {len(non_converged_files)}")
        if non_converged_files:
            with open(error_file, "w") as f:
                for file in non_converged_files:
                    f.write(str(file) + "\n")

        # ------------------ PROCESS ------------------
        N_count = 1
        total_converged = len(converged)

        # Common parent directory of all converged OUTCARs → clean relative labels
        converged_paths = [str(f) for f, _ in converged]
        common_parent = Path(os.path.commonpath(converged_paths))

        for file, lines in converged:
            configuration = safe_relative_path(file.parent, common_parent)
            start_lines = extract_lines_with_pattern(r"aborting loop because EDIFF is reached", lines)
            end_lines = extract_lines_with_pattern(r"[^ML] energy  without entropy", lines)
            ion_numb_arra = parse_ion_numbers(lines)
            ion_symb_arra = parse_ion_symbols(lines)
            syst_numb_atom = parse_total_atoms(lines)

            k = 0
            if step > 0 and step <= len(start_lines):
                result_array = list(range(0, len(start_lines), step))
            elif step > len(start_lines):
                result_array = [0, len(start_lines) - 1]
            elif step == 0:
                result_array = [0]
            else:
                result_array = [len(start_lines) - 1]

            for i, start_line in enumerate(start_lines):
                for j in range(k, len(end_lines)):
                    if start_line < end_lines[j]:
                        k = j
                        break
                if i in result_array:
                    temp_lines = lines[start_line-1:end_lines[k]]
                    temp_text = "\n".join(temp_lines)

                    latt = parse_lattice(temp_text)
                    ener = parse_energy(temp_text, syst_numb_atom, isol_ener)

                    # write configuration header
                    with open(output_path, "a") as wf:
                        wf.write(f"{syst_numb_atom}\n")
                        if viri_logi:
                            viri = parse_virial(temp_text)
                            wf.write(
                                f'Config_type={configuration} Weight=1.0 Lattice="{latt}" '
                                f'Energy={ener:.10f} Virial="{viri}" pbc="T T T" '
                                f'Properties=species:S:1:pos:R:3:forces:R:3\n'
                            )
                        else:
                            wf.write(
                                f'Config_type={configuration} Weight=1.0 Lattice="{latt}" '
                                f'Properties=species:S:1:pos:R:3:forces:R:3 '
                                f'Energy={ener:.10f} pbc="T T T"\n'
                            )

                    # write atoms and forces
                    symb_list = [sym for sym, num in zip(ion_symb_arra, ion_numb_arra) for _ in range(num)]
                    forces_block = extract_forces(temp_lines, syst_numb_atom)

                    with open(output_path, "a") as wf:
                        for sym, line in zip(symb_list, forces_block):
                            wf.write(f"{sym} {line}\n")

            # progress bar
            progress = int(N_count * 100 / total_converged)
            bar = "#" * (progress // 2) + "." * (50 - progress // 2)
            print(f"\rProgress: [{bar}] {progress}% ({N_count}/{total_converged})", end="", flush=True)
            N_count += 1

        print("")
        logger.info("NepTrainSetFromVasp done")
        logger.info(output_utils.SEP)
    except Exception:
        logger.error("NepTrainSetFromVasp failed", exc_info=True)
        logger.error(output_utils.SEP)
        raise

# ----------------------------------------
# Interactive interface
# ----------------------------------------
def GenerateInputFile():
    composite_tools.generate_input_file(DEFAULT_PARAMS)

def InteractiveInterface():
    params_dict = composite_tools.interactive_parameter_input(DEFAULT_PARAMS)
    NepTrainSetFromVasp(params_dict)
def SingleRun(args):
    params = composite_tools.single_run(
        DEFAULT_PARAMS, "input_structure output", args
    )
    NepTrainSetFromVasp(params)
