# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import glob
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import IO

from ..paths import ISAACLAB_ROOT

# Short script names supported by ``isaaclab -p``.
_PYTHON_SCRIPT_ALIASES = {
    "train.py": ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "train.py",
    "train_multigpu.py": ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "train_multigpu.py",
    "play.py": ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "play.py",
}

# ANSI colors.
_ANSI_COLOR_RESET = "\033[0m"
_ANSI_COLOR_INFO = "\033[36m"  # cyan
_ANSI_COLOR_WARNING = "\033[1;93m"  # bold bright yellow, as in ColoredFormatter
_ANSI_COLOR_ERROR = "\033[1;91m"  # bold bright red, as in ColoredFormatter
_ANSI_COLOR_DEBUG = "\033[1;32m"  # bold green


def _colorize(text: str, color: str, stream: IO[str]) -> str:
    """Colorize bit of text, if the stream supports colors or colors aren't disabled.

    Args:
        text: Text to colorize.
        color: ANSI color code prefix.
        stream: Output stream used to detect color support.

    Returns:
        Colorized text when supported; otherwise the original text.
    """
    # The CLI keeps its own copy of the color check, because it must load before the runtime dependencies of
    # isaaclab.utils are installed.
    if os.environ.get("NO_COLOR"):
        return text
    if not os.environ.get("FORCE_COLOR") and (
        os.environ.get("TERM") == "dumb" or not (hasattr(stream, "isatty") and stream.isatty())
    ):
        return text
    return f"{color}{text}{_ANSI_COLOR_RESET}"


def print_info(message: str, stream: IO[str] = sys.stdout) -> None:
    """Print informational message.

    Args:
        message: Message text to print.
        stream: Output stream where the message is written.
    """
    label = _colorize("[INFO]", _ANSI_COLOR_INFO, stream)
    print(f"{label} {message}", file=stream)


def print_warning(message: str, stream: IO[str] = sys.stdout) -> None:
    """Print warning message.

    Args:
        message: Message text to print.
        stream: Output stream where the message is written.
    """
    label = _colorize("[WARNING]", _ANSI_COLOR_WARNING, stream)
    print(f"{label} {message}", file=stream)


def print_error(message: str, stream: IO[str] = sys.stderr) -> None:
    """Print error message.

    Args:
        message: Message text to print.
        stream: Output stream where the message is written.
    """
    label = _colorize("[ERROR]", _ANSI_COLOR_ERROR, stream)
    print(f"{label} {message}", file=stream)


def print_debug(message: str, stream: IO[str] = sys.stdout) -> None:
    """Print debug message, when debugging is enabled.

    Args:
        message: Message text to print.
        stream: Output stream where the message is written.
    """
    if os.environ.get("DEBUG") != "1":
        return
    label = _colorize("[DEBUG]", _ANSI_COLOR_DEBUG, stream)
    print(f"{label} {message}", file=stream)


def run_command(cmd: list[str], *, cwd: Path = ISAACLAB_ROOT, env: dict[str, str] | None = None) -> None:
    """Run an argument vector and propagate the child process status to the CLI."""
    print_debug(f"Running in {cwd}: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, cwd=cwd, env=env, check=True)
    except subprocess.CalledProcessError as error:
        print_error(f"Command failed with code {error.returncode}: {' '.join(cmd)}")
        raise SystemExit(error.returncode) from error
    except KeyboardInterrupt:
        raise SystemExit(130) from None


def run_python_command(script_or_module: str | Path, args: list[str]) -> None:
    """Run Python in the caller's working directory using the active interpreter."""
    script = _PYTHON_SCRIPT_ALIASES.get(str(script_or_module), script_or_module)
    env = None
    # Torch bundles libgomp. Load the system copy first on Linux ARM to avoid conflicting runtimes.
    if platform.system() == "Linux" and platform.machine().lower() in ("aarch64", "arm64"):
        preload = os.environ.get("LD_PRELOAD", "").split(":")
        missing = [path for path in sorted(glob.glob("/lib/*/libgomp.so.1")) if path not in preload]
        if missing:
            env = dict(os.environ, LD_PRELOAD=":".join(filter(None, missing + preload)))
    run_command([sys.executable, str(script), *args], cwd=Path.cwd(), env=env)
