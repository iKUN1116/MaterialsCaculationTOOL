# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""Core package for configuration parsing and script execution."""

from .read_input_file import ConfigurationProcessor
from .run_function import (
    RunFunction,
    execute_all_run_sections,
    execute_special_section,
)
from .process_tools import (
    generate_variable_pairs,
    interactive_input,
    parse_string,
    prepare_run_sections,
    process_run_section,
    process_run_section_vars,
    run_scripts_function,
    safe_eval,
    substitute_variables,
)

__all__ = [
    "ConfigurationProcessor",
    "RunFunction",
    "execute_all_run_sections",
    "execute_special_section",
    "generate_variable_pairs",
    "interactive_input",
    "parse_string",
    "prepare_run_sections",
    "process_run_section",
    "process_run_section_vars",
    "run_scripts_function",
    "safe_eval",
    "substitute_variables",
]
