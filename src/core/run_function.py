# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Run-function orchestrator.

Iterates over parsed sections, substitutes variables, and dispatches
either built-in ``Run`` logic or external scripts.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from .process_tools import (
    process_run_section,
    process_run_section_vars,
    substitute_variables,
    run_scripts_function,
    interactive_input,
    prepare_run_sections,
)
from .read_input_file import ConfigurationProcessor

logger = logging.getLogger(__name__)

# Resolved once at import time — the scripts directory relative to core/.
_SCRIPTS_ROOT = (Path(__file__).resolve().parent.parent / "scripts").resolve()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _script_path(func_name: str) -> str:
    """Build the absolute filesystem path to a script from its function key.

    Example: ``"SE/Surface"`` → ``/path/to/src/scripts/SE/Surface.py``.
    """
    return str(_SCRIPTS_ROOT / f"{func_name}.py")


def _execute_section(
    run_section: Dict[str, Any],
    input_sections: ConfigurationProcessor,
    section_info: List[str],
) -> bool:
    """Execute a single section if its name belongs to *section_info*.

    Returns True on success (or skip), False on failure.
    A failure in one section does **not** prevent subsequent sections
    from executing.
    """
    if run_section["section"] not in section_info:
        return True

    try:
        func_name = run_section["function"]
        if func_name == "Run":
            _execute_run_section(run_section, input_sections)
        else:
            run_scripts_function(_script_path(func_name), run_section)
        return True
    except Exception:
        return False


def _execute_run_section(
    section: Dict[str, Any], input_sections: ConfigurationProcessor
) -> bool:
    """Execute a single Run-type section (resolving includes and variables).

    Returns True if all child sections succeeded, False if any failed.
    """
    section_info = process_run_section(section)
    run_sections = prepare_run_sections(section_info, input_sections)
    section_vars = process_run_section_vars(section)

    if not section_vars or len(section_vars) == 1:
        # Single (or zero) variable set — substitute directly.
        variables = section_vars[0] if section_vars else {}
        # substitute_variables already shallow-copies each section dict,
        # so no deepcopy is needed here.
        substituted = substitute_variables(run_sections, variables)
        results = [
            _execute_section(sec, input_sections, section_info)
            for sec in substituted
        ]
        return all(results)
    else:
        # Multiple variable combinations — loop over each.
        return _loop_run(section_vars, run_sections, input_sections, section_info)


def _loop_run(
    variable_definitions: List[Dict[str, Any]],
    run_sections: List[Dict[str, Any]],
    input_sections: ConfigurationProcessor,
    section_info: List[str],
) -> bool:
    """Loop over variable combinations and execute each substituted section.

    A failure in one iteration or section does not stop the sweep —
    remaining combinations and sections continue to execute.

    Returns True if all iterations succeeded, False otherwise.
    """
    total = len(variable_definitions)
    all_ok = True
    for i, variables in enumerate(variable_definitions, 1):
        logger.info("Iteration %d/%d, variables=%s", i, total, variables)
        # substitute_variables already shallow-copies each section dict.
        substituted = substitute_variables(run_sections, variables)
        for sec in substituted:
            ok = _execute_section(sec, input_sections, section_info)
            if not ok:
                all_ok = False
    return all_ok


def _print_batch_summary(results: dict[str, bool]) -> None:
    """Print a result line at the end of batch execution."""
    if not results:
        return
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        logger.warning(
            "Some sections failed. See error messages above for details."
        )
    else:
        logger.info("All sections executed successfully.")


def execute_all_run_sections(
    input_sections: Optional[ConfigurationProcessor] = None,
) -> None:
    """
    Execute every top-level ``[Run]`` section.

    Sections that are *included* by another ``[Run]`` section are skipped
    to avoid double execution.

    A failure in one section does **not** stop the batch — remaining
    sections continue to execute.  A summary of passed/failed sections
    is printed at the end.
    """
    input_sections = input_sections or ConfigurationProcessor()
    run_sections = input_sections.run_sections

    # Collect all section names that are included by any Run section.
    included_sections: set[str] = set()
    for r in run_sections:
        included_sections.update(process_run_section(r))

    results: dict[str, bool] = {}
    for section in run_sections:
        if section["section"] not in included_sections:
            sec_name = section["section"]
            ok = _execute_run_section(section, input_sections)
            results[sec_name] = ok

    # --- Summary ---
    _print_batch_summary(results)


def execute_special_section(
    input_sections: Optional[ConfigurationProcessor] = None,
    specify_run_sections: Optional[List[str]] = None,
) -> None:
    """
    Execute only the user-specified sections (by name).

    If *specify_run_sections* is omitted, the user is prompted interactively.

    A failure in one section does **not** stop the batch — remaining
    sections continue to execute.  A summary is printed at the end.
    """
    input_sections = input_sections or ConfigurationProcessor()

    if specify_run_sections is None:
        specify_run_sections = interactive_input(
            "Please enter section names (space separated): "
        )

    if not specify_run_sections:
        logger.warning("No section names provided.")
        return

    # O(1) lookup via section_map when available.
    smap = input_sections.section_map
    selected = [
        smap[name] for name in specify_run_sections if name in smap
    ]

    if not selected:
        logger.warning("No matching sections found for: %s", specify_run_sections)
        return

    results: dict[str, bool] = {}
    for run_section in selected:
        sec_name = run_section["section"]
        try:
            if run_section["function"] == "Run":
                ok = _execute_run_section(run_section, input_sections)
            else:
                run_scripts_function(_script_path(run_section["function"]), run_section)
                ok = True
        except Exception:
            ok = False
        results[sec_name] = ok

    # --- Summary ---
    _print_batch_summary(results)


def RunFunction(func_path: str, func_name: str) -> Any:
    """
    Directly run a script function by path and name.

    This is the entry point used by ``ToolMenu.run_task()``.

    Parameters
    ----------
    func_path : str
        Relative path within ``scripts/``, e.g. ``"BF/Eos.py"``.
    func_name : str
        Name of the function to call inside the script.
    """
    # mode=False  → last path component is the function name.
    # The func_name is appended as a synthetic path segment so
    # run_scripts_function extracts it as the function name.
    full_path = f"../scripts/{func_path}/{func_name}"
    return run_scripts_function(full_path, None, False)
