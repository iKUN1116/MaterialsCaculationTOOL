# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Basic parameter parsing, type conversion, directory creation,
and configuration file I/O utilities.
"""

from pathlib import Path
import configparser
import logging
from typing import List, Dict, Any, Optional, Union, Callable
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Parameter merging
# ---------------------------------------------------------------------------


def merge_default_parameters(
    params_dict: Optional[Dict[str, Any]], default_params: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Merge user-supplied parameters with defaults.

    User values override defaults. Returns a new dictionary.
    """
    params_dict = params_dict or {}
    return {**default_params, **params_dict}


# ---------------------------------------------------------------------------
# Directory creation
# ---------------------------------------------------------------------------


def ensure_directory(path: Union[str, Path], only_parents: bool = True) -> bool:
    """
    Create the directory or its parent path if it does not exist.

    Parameters
    ----------
    path : str or Path
        Target file or directory path.
    only_parents : bool
        If True, create the parent directory of ``path``.
        If False, create ``path`` itself.

    Returns
    -------
    bool
        True on success, False on failure.
    """
    try:
        target = Path(path)
        target_to_create = target.parent if only_parents else target
        target_to_create.mkdir(parents=True, exist_ok=True)
        return True
    except PermissionError as exc:
        logger.error("Permission denied: %s", exc)
    except OSError as exc:
        logger.error("Filesystem error: %s", exc)
    except Exception as exc:
        logger.exception("Unexpected error while creating directory: %s", exc)
    return False


# ---------------------------------------------------------------------------
# Single-line type parsing
# ---------------------------------------------------------------------------

_NUM_PATTERN = re.compile(r"^[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?$")
_RANGE_PATTERN = re.compile(r"^\s*(-?\d+)\s*-\s*(-?\d+)\s*$")


def parse_parameter_value(line: Union[str, None]) -> Any:
    """
    Parse a configuration string into a Python value.

    Supports booleans, None, integers, floats, numeric ranges (e.g. "1-5"),
    and space-separated lists.

    Parameters
    ----------
    line : str or None
        Raw string from the input file.

    Returns
    -------
    Any
        Parsed Python object.
    """
    if line is None:
        return None

    line = str(line).strip()
    if not line:
        return line

    upper = line.upper()
    if upper in {"TRUE", "T", "YES", "ON"}:
        return True
    if upper in {"FALSE", "F", "NO", "OFF"}:
        return False
    if upper in {"NONE", "NULL"}:
        return None

    if _NUM_PATTERN.match(line):
        try:
            return float(line) if ("." in line or "E" in upper) else int(line)
        except ValueError:
            pass

    match = _RANGE_PATTERN.match(line)
    if match:
        start, end = int(match.group(1)), int(match.group(2))
        step = 1 if start <= end else -1
        return list(range(start, end + step, step))

    tokens = line.split()
    if len(tokens) == 1:
        return line

    result: List[Any] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        up = token.upper()
        if up in {"TRUE", "T", "YES", "ON"}:
            result.append(True)
            continue
        if up in {"FALSE", "F", "NO", "OFF"}:
            result.append(False)
            continue
        if up in {"NONE", "NULL"}:
            result.append(None)
            continue
        if _NUM_PATTERN.match(token):
            try:
                num = float(token) if ("." in token or "E" in up) else int(token)
                result.append(num)
                continue
            except ValueError:
                pass
        m = _RANGE_PATTERN.match(token)
        if m:
            start, end = int(m.group(1)), int(m.group(2))
            step = 1 if start <= end else -1
            result.extend(range(start, end + step, step))
            continue
        result.append(token)

    flattened = []
    for v in result:
        if isinstance(v, list):
            flattened.extend(v)
        else:
            flattened.append(v)

    return flattened if len(flattened) > 1 else flattened[0]


# ---------------------------------------------------------------------------
# Config file I/O
# ---------------------------------------------------------------------------


def load_config_names(input_file: Union[str, Path] = "input.in") -> List[str]:
    """
    Load a configuration file and return a list of section names.

    If the file does not exist, an empty file is created automatically.

    Parameters
    ----------
    input_file : str or Path
        Path to the configuration file.

    Returns
    -------
    List[str]
        Ordered list of section names.
    """
    path = Path(input_file)
    if not path.exists():
        path.write_text("# Configuration file\n", encoding="utf-8")
        logger.info("Input file created: %s", path)
        return []

    config = configparser.ConfigParser(interpolation=None)
    config.optionxform = str
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            config.read(path, encoding=enc)
            break
        except UnicodeDecodeError:
            logger.warning("Failed to decode with %s", enc)
    else:
        raise UnicodeDecodeError("Cannot decode configuration file.")

    logger.info("Loaded configuration file: %s", path.resolve())
    return config.sections()


def save_config_section(config_section: Dict[str, Any], output_path: Union[str, Path]) -> bool:
    """
    Append a single configuration section to a file.

    Parameters
    ----------
    config_section : dict
        Must contain ``"section"`` and ``"data"`` keys.
    output_path : str or Path
        Target file path.

    Returns
    -------
    bool
        True on success, False on failure.
    """
    config = configparser.ConfigParser()
    config.optionxform = str
    config.add_section(config_section["section"])
    for key, value in config_section["data"].items():
        config.set(config_section["section"], key, str(value))

    try:
        with open(output_path, "a", encoding="utf-8") as file:
            file.write("\n")
            config.write(file)
        logger.info("Saved configuration to %s", output_path)
        return True
    except Exception as exc:
        logger.error("Failed to save configuration: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Interactive input
# ---------------------------------------------------------------------------


def interactive_input(
    hint: str, validator: Optional[Callable[[List[str]], bool]] = None
) -> List[str]:
    """
    Prompt the user for input with optional validation and retry logic.

    Parameters
    ----------
    hint : str
        Prompt string displayed to the user.
    validator : callable, optional
        Function that receives a list of tokens and returns True/False.

    Returns
    -------
    List[str]
        Tokenised user input, or an empty list if the user pressed Enter
        or reached the maximum number of retries.
    """
    if not isinstance(hint, str):
        raise ValueError("Hint must be a string")

    for attempt in range(5):
        try:
            user_input = input(hint).strip()
            if not user_input:
                return []
            words = user_input.split()
            if validator and not validator(words):
                logger.info(
                    "Invalid input. Attempts remaining: %d", 4 - attempt
                )
                continue
            return words
        except EOFError:
            logger.info("Input cancelled.")
            return []
        except Exception as exc:
            logger.error("Input error: %s", exc)
    logger.info("Too many failed attempts.")
    return []
