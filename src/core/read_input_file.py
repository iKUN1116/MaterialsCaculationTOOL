# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Configuration file loader and parser.

Reads standard ``.in`` files (configparser syntax) with support for
multiple encodings and comment stripping.
"""

import configparser
import logging
from pathlib import Path
from typing import Dict, List, Any, Union, Optional
from functools import cached_property

logger = logging.getLogger(__name__)

# Characters that introduce inline comments.
_COMMENT_CHARS = ("#", "!")

# Default input filename.
_DEFAULT_INPUT_FILE = "input.in"

# Encodings to try, in order of preference.
_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1")


class ConfigurationProcessor:
    """
    Load and parse an MCT input file.

    Sections are stored as dictionaries accessible via the ``sections``
    property.  The ``section_map`` and ``run_sections`` properties are
    lazily computed and cached for efficient lookups during batch runs.

    Attributes
    ----------
    sections : List[Dict[str, Any]]
        All parsed sections in file order.
    section_map : Dict[str, Dict[str, Any]]
        O(1) name → section lookup.
    run_sections : List[Dict[str, Any]]
        Subset of sections whose ``function`` field equals ``"Run"``.
    """

    def __init__(self, input_file: Union[str, Path] = _DEFAULT_INPUT_FILE) -> None:
        self.input_file = Path(input_file).resolve()
        self._sections: List[Dict[str, Any]] = []
        self._load_config_from_file()

    # ---- public read-only properties ------------------------------------

    @property
    def sections(self) -> List[Dict[str, Any]]:
        """Return all parsed sections in file order."""
        return self._sections

    @cached_property
    def section_map(self) -> Dict[str, Dict[str, Any]]:
        """O(1) name → section dict lookup, built once."""
        return {s["section"]: s for s in self._sections}

    @cached_property
    def run_sections(self) -> List[Dict[str, Any]]:
        """Return sections whose ``function`` field is ``"Run"``."""
        execution_sections = []
        missing_function_count = 0

        for section in self._sections:
            func_name = section.get("function")
            if not func_name:
                missing_function_count += 1
                logger.warning(
                    "Section '%s' missing 'function'", section.get("section")
                )
                continue
            if func_name.strip() == "Run":
                execution_sections.append(section)

        if missing_function_count:
            logger.info("%d section(s) missing 'function'", missing_function_count)
        if not execution_sections:
            logger.warning(
                "No executable sections found in file: %s", self.input_file
            )
        return execution_sections

    # ---- internal helpers -----------------------------------------------

    def _load_config_from_file(self) -> None:
        """Read the file, trying multiple encodings."""
        if not self.input_file.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self.input_file}"
            )

        content = self._read_with_fallback_encoding()

        config = configparser.ConfigParser(interpolation=None)
        config.optionxform = str
        config.read_string(content)

        logger.info("Loaded configuration file: %s", self.input_file)

        self._sections = [
            {
                "section": name,
                **{k: self._clean_value(v) for k, v in config.items(name)},
            }
            for name in config.sections()
        ]

    def _read_with_fallback_encoding(self) -> str:
        """Try each supported encoding until one succeeds."""
        for enc in _ENCODINGS:
            try:
                return self.input_file.read_text(encoding=enc)
            except UnicodeDecodeError:
                logger.warning("Failed decoding with %s, retrying...", enc)
        raise UnicodeDecodeError(
            _ENCODINGS[0],
            b"",
            0,
            0,
            "Failed to read config file with supported encodings",
        )

    @staticmethod
    def _clean_value(line: str) -> str:
        """Strip trailing backslashes, surrounding whitespace, and inline comments."""
        if not isinstance(line, str):
            return line
        line = line.rstrip("\n\\").strip()
        for ch in _COMMENT_CHARS:
            idx = line.find(ch)
            if idx != -1:
                line = line[:idx].strip()
        return line
