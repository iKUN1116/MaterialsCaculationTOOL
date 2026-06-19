# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Configuration parsing, variable expansion, and script dispatch utilities.

This module handles the low-level machinery for reading MCT input files,
generating variable combinations, substituting placeholders, and loading
user scripts dynamically.
"""

import re
import importlib.util
import os
import logging
import itertools
import math
import ast
from typing import Dict, List, Any, Optional, Callable
from numbers import Number
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants (computed once, reused across calls)
# ---------------------------------------------------------------------------

_MODULE_CACHE: dict[str, Any] = {}
_EVAL_CACHE: dict[str, Any] = {}

# Pre-compute the safe math environment for variable substitution.
_SAFE_MATH_ENV: Dict[str, Any] = {
    k: getattr(math, k) for k in dir(math) if not k.startswith("_")
}

# Pattern for ${expr} substitution — compiled once at import time.
_SUBSTITUTION_PATTERN: re.Pattern = re.compile(r"\$\{([^}]*)\}")

# Pattern for numeric range expansion (e.g. "1-5" → ["1","2","3","4","5"]).
_RANGE_PATTERN: re.Pattern = re.compile(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$")


# ---------------------------------------------------------------------------
# Safe expression evaluation
# ---------------------------------------------------------------------------


def safe_eval(expr: str, env: dict) -> Any:
    """
    Evaluate a mathematical expression in a restricted namespace.

    Only names present in *env* and basic arithmetic operations are allowed.
    Results are cached by (expr, frozen-env-keys) to avoid re-compilation
    during batch parameter sweeps.
    """
    cache_key = (expr, tuple(sorted(env.keys())))
    cached = _EVAL_CACHE.get(cache_key)
    if cached is not None:
        try:
            return eval(cached, {"__builtins__": {}}, env)
        except Exception:
            return expr

    try:
        tree = ast.parse(expr, mode="eval")
        code = compile(tree, "<safe_eval>", "eval")
        _EVAL_CACHE[cache_key] = code
        return eval(code, {"__builtins__": {}}, env)
    except Exception:
        return expr


# ---------------------------------------------------------------------------
# String parsing
# ---------------------------------------------------------------------------


def _to_num(token: str) -> Any:
    """Convert a string token to int, float, or leave as-is."""
    try:
        return int(token)
    except ValueError:
        try:
            return float(token)
        except ValueError:
            return token


def _build_range(start: float, end: float, step: float) -> List[float]:
    """Build a numeric sequence from start to end (inclusive) with step."""
    if step == 0:
        return [start]
    seq = []
    current = start
    while (current <= end) if step > 0 else (current >= end):
        seq.append(
            int(current)
            if abs(current - round(current)) < 1e-9
            else round(current, 6)
        )
        current += step
    return seq


def _parse_bracket_content(inner: str) -> Any:
    """Parse the content inside square brackets: ranges, comma-lists, or single values."""
    inner = inner.strip()
    if ":" in inner:
        parts = [p.strip() for p in inner.split(":")]
        if len(parts) >= 2:
            try:
                start, end = map(_to_num, parts[:2])
                step = _to_num(parts[2]) if len(parts) > 2 else 1
                return _build_range(start, end, step)
            except (ValueError, TypeError):
                pass
        return f"[{inner}]"  # fallback: return as-is
    elif "," in inner:
        return [_to_num(x.strip()) for x in inner.split(",")]
    else:
        return _to_num(inner)


def parse_string(s: str) -> List[Any]:
    """
    Parse a configuration string into a list of Python values.

    Supports bracketed ranges ``[start:end:step]``, comma-separated lists,
    and individual tokens. Numbers are cast to ``int`` or ``float``.
    """
    if not isinstance(s, str):
        return [s]

    s = s.strip()
    tokens = re.findall(r"\[[^\]]*\]|\S+", s)
    result = []

    for token in tokens:
        token = token.strip()
        if token.startswith("[") and token.endswith("]"):
            result.append(_parse_bracket_content(token[1:-1]))
        elif "," in token:
            result.append([_to_num(x.strip()) for x in token.split(",")])
        else:
            result.append(_to_num(token))
    return result


# ---------------------------------------------------------------------------
# Variable combination generation
# ---------------------------------------------------------------------------


def generate_variable_pairs(config_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Generate the Cartesian product of variable definitions.

    Each entry in *config_list* is a dict with ``"vars"`` and ``"values"``.
    Multi-var entries with unequal-length value lists are padded to the
    longest list using the last element of the shorter list(s).
    """
    processed_configs = []

    for config in config_list:
        vars_list = config["vars"]
        values = config["values"]

        if len(vars_list) == 1:
            # Single variable: each value may itself be a list → flatten.
            flat = []
            for v in values:
                if isinstance(v, list):
                    flat.extend({vars_list[0]: item} for item in v)
                else:
                    flat.append({vars_list[0]: v})
            processed_configs.append(flat)
        else:
            # Multi-variable: zip with padding.
            max_len = max(len(v) if isinstance(v, list) else 1 for v in values)
            padded = []
            for v in values:
                if isinstance(v, list):
                    padded.append(v + [v[-1]] * (max_len - len(v)) if len(v) < max_len else v)
                else:
                    padded.append([v] * max_len)
            combos = [
                {vars_list[j]: padded[j][i] for j in range(len(vars_list))}
                for i in range(max_len)
            ]
            processed_configs.append(combos)

    # Cartesian product across all config groups, then merge dicts.
    all_combos = []
    for combo in itertools.product(*processed_configs):
        merged: Dict[str, Any] = {}
        for d in combo:
            merged.update(d)
        all_combos.append(merged)
    return all_combos


# ---------------------------------------------------------------------------
# Variable substitution
# ---------------------------------------------------------------------------


def _format_value(value: Any) -> str:
    """Format a value for in-string substitution, stripping trailing zeros."""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        formatted = f"{value:.6f}".rstrip("0").rstrip(".")
        return formatted or "0"
    return str(value)


def substitute_variables(
    doc: List[Dict[str, Any]], variables: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """
    Replace ``${expr}`` placeholders in a list of section dictionaries.

    *variables* are injected into a safe evaluation environment that also
    exposes the ``math`` module.

    Each section is shallow-copied before substitution, so the caller does
    not need to deepcopy the input list.
    """
    env = {**_SAFE_MATH_ENV, **variables}

    def _replace_expr(match: re.Match) -> str:
        expr = match.group(1).strip()
        # Simple variable name → direct lookup (fast path).
        if re.fullmatch(r"[a-zA-Z_]\w*", expr):
            val = variables.get(expr)
            if val is not None:
                return _format_value(val)
            return match.group(0)
        # Expression → safe evaluation.
        result = safe_eval(expr, env)
        return _format_value(result) if isinstance(result, Number) else match.group(0)

    updated = []
    for section in doc:
        copy = section.copy()
        for k, v in copy.items():
            if isinstance(v, str):
                copy[k] = _SUBSTITUTION_PATTERN.subn(_replace_expr, v)[0]
        updated.append(copy)
    return updated


# ---------------------------------------------------------------------------
# Script dispatch with caching
# ---------------------------------------------------------------------------


def run_scripts_function(
    func_path: str,
    params_dict: Optional[Dict[str, Any]] = None,
    mode: bool = True,
) -> Any:
    """
    Dynamically import a script and call a named function inside it.

    Modules are cached to avoid repeated disk I/O during batch runs.

    Parameters
    ----------
    func_path : str
        Relative path to the script (e.g. ``"../scripts/BF/Eos.py"``).
    params_dict : dict, optional
        Keyword arguments passed to the target function when *mode* is True.
    mode : bool
        If True, *func_path* points to a script whose stem is the function name.
        If False, the last path component is the function name.
    """
    if not func_path or not isinstance(func_path, str):
        raise ValueError("func_path must be a valid string")

    params_dict = params_dict or {}
    current_dir = Path(__file__).parent

    if mode:
        script_abs_path = (current_dir / func_path).resolve()
        function_name = os.path.splitext(os.path.basename(func_path))[0]
    else:
        p = Path(func_path)
        script_abs_path = (current_dir / p.parent).resolve()
        function_name = p.name

    if not script_abs_path.exists():
        raise FileNotFoundError(f"Script file not found: {script_abs_path}")

    module = _MODULE_CACHE.get(script_abs_path)
    if module is None:
        spec = importlib.util.spec_from_file_location(function_name, script_abs_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULE_CACHE[script_abs_path] = module

    func = getattr(module, function_name, None)
    if not callable(func):
        raise AttributeError(
            f"'{function_name}' not found or not callable in {script_abs_path}"
        )

    return func(params_dict) if mode else func()


# ---------------------------------------------------------------------------
# Interactive prompting
# ---------------------------------------------------------------------------


def interactive_input(
    hint: str, validator: Optional[Callable[[List[str]], bool]] = None
) -> List[str]:
    """
    Prompt the user for input with validation and retry logic.

    Returns a list of whitespace-separated tokens.
    """
    max_attempts = 5
    for attempt in range(max_attempts):
        try:
            user_input = input(hint).strip()
            if not user_input:
                return []
            words = user_input.split()
            if validator and not validator(words):
                print(f"Invalid input. Attempts remaining: {max_attempts - attempt - 1}")
                continue
            return words
        except (EOFError, KeyboardInterrupt):
            print("\nInput cancelled.")
            return []
    print("Too many failed attempts.")
    return []


# ---------------------------------------------------------------------------
# Run-section helpers
# ---------------------------------------------------------------------------


def process_run_section(section: Dict[str, Any]) -> List[str]:
    """
    Expand the ``include`` field of a run section.

    Supports space-separated tokens and numeric range expansion
    (e.g. ``"1-5"`` → ``["1","2","3","4","5"]``).
    """
    include_field = section.get("include", "")
    if not include_field:
        logger.warning(
            "Section [%s] missing 'include'.", section.get("section", "unknown")
        )
        return []

    tokens = include_field.strip().split()
    expanded: List[str] = []

    for token in tokens:
        token = token.strip()
        if not token:
            continue

        match = _RANGE_PATTERN.match(token)
        if match:
            start, end = map(int, match.groups())
            step = 1 if start <= end else -1
            expanded.extend(str(i) for i in range(start, end + step, step))
            continue

        # Accept plain integers (including negative).
        if token.lstrip("-").isdigit():
            expanded.append(token)
            continue

        # Accept any other identifier (e.g. string section names).
        expanded.append(token)

    return expanded


def process_run_section_vars(section: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect ``var*`` keys from a section and generate variable combinations."""
    variable_definitions = []
    for var_name, value in section.items():
        if var_name.lower().startswith("var"):
            var_names = var_name.split()[1:]
            var_values = parse_string(value)
            if len(var_names) != len(var_values):
                raise ValueError(f"Mismatch: {var_names} vs {var_values}")
            variable_definitions.append({"vars": var_names, "values": var_values})
    return generate_variable_pairs(variable_definitions)


def prepare_run_sections(
    execute_sections: List[str], input_sections: Any
) -> List[Dict[str, Any]]:
    """
    Resolve section names to their full dictionaries from the input processor.

    Uses a dict-based lookup (``section_map`` cached property) when available
    for O(1) access; falls back to linear scan for plain lists.
    """
    # Fast path: ConfigurationProcessor exposes a section_map.
    section_map = getattr(input_sections, "section_map", None)
    if section_map is not None:
        result = []
        for name in execute_sections:
            match = section_map.get(name)
            if match:
                result.append(match)
            else:
                logger.warning("Section not found: %s", name)
        return result

    # Fallback: linear scan (compatible with plain lists).
    result = []
    for section_name in execute_sections:
        match = next(
            (s for s in input_sections.sections if s["section"] == section_name), None
        )
        if match:
            result.append(match)
        else:
            logger.warning("Section not found: %s", section_name)
    return result
