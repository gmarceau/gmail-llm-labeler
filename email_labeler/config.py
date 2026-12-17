"""The config error type and the default data and log directories.

The config itself is the label config (label_config.py, read with
misty-config); nothing here reads an environment variable or a .env file.
"""

import os
from pathlib import Path

import misty_config

from .errors import CLIError


class ConfigError(CLIError, misty_config.ConfigError, ValueError):
    """Raised when a config file is missing, malformed, or has invalid values
    (e.g. sender rules whose values are not configured categories). A
    misty_config.ConfigError, so it is the one error type the label config
    raises. A CLIError, so the entry point exits 2 on it."""


def get_default_data_dir() -> Path:
    """Get platform-appropriate default data directory.

    Returns:
        Path to default data directory:
        - Linux/Mac: ~/.local/share/gmail-llm-labeler/
        - Windows: %LOCALAPPDATA%/gmail-llm-labeler/
        - Fallback: ./data/
    """
    if os.name == "posix":  # Unix-like systems
        base = Path.home() / ".local" / "share" / "gmail-llm-labeler"
    elif os.name == "nt":  # Windows
        base = (
            Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "gmail-llm-labeler"
        )
    else:
        base = Path("./data")

    return base


def get_default_log_dir() -> Path:
    """Get platform-appropriate default log directory.

    Returns:
        Path to default log directory:
        - Linux/Mac: ~/.local/share/gmail-llm-labeler/logs/
        - Windows: %LOCALAPPDATA%/gmail-llm-labeler/logs/
        - Fallback: ./logs/
    """
    return get_default_data_dir() / "logs"


# The direct openai service's key (llm_service), read from the environment.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
