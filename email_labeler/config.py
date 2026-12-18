"""The config error type and the default data and log directories.

The config itself is the label config (label_config.py, read with
misty-config); nothing here reads an environment variable or a .env file.
"""

import os

import misty_config
from plumbum import local
from plumbum.path import LocalPath

from .errors import CLIError


class ConfigError(CLIError, misty_config.ConfigError, ValueError):
    """Raised when a config file is missing, malformed, or has invalid values
    (e.g. sender rules whose values are not configured categories). A
    misty_config.ConfigError, so it is the one error type the label config
    raises. A CLIError, so the entry point exits 2 on it."""


def get_default_data_dir() -> LocalPath:
    """Get platform-appropriate default data directory.

    Returns:
        Path to default data directory:
        - Linux/Mac: ~/.local/share/gmail-llm-labeler/
        - Windows: %LOCALAPPDATA%/gmail-llm-labeler/
        - Fallback: ./data/ (under the working directory)
    """
    if os.name == "posix":  # Unix-like systems
        base = local.path("~", ".local", "share", "gmail-llm-labeler")
    elif os.name == "nt":  # Windows
        base = local.path(local.env.get("LOCALAPPDATA", "~/AppData/Local"), "gmail-llm-labeler")
    else:
        base = local.path("data")

    return base


def get_default_log_dir() -> LocalPath:
    """Get platform-appropriate default log directory.

    Returns:
        Path to default log directory:
        - Linux/Mac: ~/.local/share/gmail-llm-labeler/logs/
        - Windows: %LOCALAPPDATA%/gmail-llm-labeler/logs/
        - Fallback: ./data/logs/ (under the working directory)
    """
    return get_default_data_dir() / "logs"
