# Developer: Qiankun Tan
# Affiliation: Institute of Metal Research, Chinese Academy of Sciences
# Contact: qiankun_tan@outlook.com

"""
Unified console output formatting for all scripts.

Usage in scripts::

    from utils.output_utils import SEP, SEP_MINOR
    from utils.output_utils import print_header, print_footer, print_section
    from utils.output_utils import print_result, print_step, print_warning

    logger = logging.getLogger(__name__)

    def MyFunction(params=None):
        print_header(logger, "MyFunction")
        print_result(logger, "Input file", input_path)
        print_section(logger, "Processing")
        ...
        print_footer(logger)
"""

import logging

# ---------------------------------------------------------------------------
# Standard separators
# ---------------------------------------------------------------------------
SEP = "=" * 60
SEP_MINOR = "-" * 60


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------
def get_logger(name: str = None) -> logging.Logger:
    """Return a logger for *name* (defaults to ``__name__`` of the caller).

    Callers should still use ``logging.getLogger(__name__)`` directly so that
    each module gets its own named logger.  This is just a thin shorthand.
    """
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Section banners
# ---------------------------------------------------------------------------
def print_header(logger: logging.Logger, title: str = None) -> None:
    """Open a major section."""
    logger.info(SEP)
    if title:
        logger.info(title)


def print_footer(logger: logging.Logger, title: str = None) -> None:
    """Close a major section."""
    if title:
        logger.info(title)
    logger.info(SEP)


def print_section(logger: logging.Logger, title: str) -> None:
    """Print a sub-section title with minor separators."""
    logger.info("")
    logger.info(SEP_MINOR)
    logger.info(title)
    logger.info(SEP_MINOR)


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------
def print_step(logger: logging.Logger, msg: str) -> None:
    """Log a processing step."""
    logger.info(f"  {msg}")


def print_result(logger: logging.Logger, label: str, value) -> None:
    """Log a key-value result pair."""
    logger.info(f"  {label:<24s}: {value}")


def print_warning(logger: logging.Logger, msg: str) -> None:
    """Log a warning."""
    logger.warning(f"  {msg}")


def print_error(logger: logging.Logger, msg: str) -> None:
    """Log an error."""
    logger.error(f"  {msg}")
