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
from typing import IO, Any

from ..paths import ISAACLAB_ROOT

# Default path to look for Isaac Sim is _isaac_sim symlink.
DEFAULT_ISAAC_SIM_PATH = ISAACLAB_ROOT / "_isaac_sim"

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


def is_windows() -> bool:
    """Check if the platform is Windows."""
    return platform.system().lower() == "windows"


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


def run_command(
    cmd: list[str], *, cwd: Path = ISAACLAB_ROOT, check: bool = True, **kwargs: Any
) -> subprocess.CompletedProcess:
    """Run an argument vector and propagate the child process status to the CLI."""
    print_debug(f"Running in {cwd}: {' '.join(cmd)}")
    try:
        return subprocess.run(cmd, cwd=cwd, check=check, **kwargs)
    except subprocess.CalledProcessError as error:
        print_error(f"Command failed with code {error.returncode}: {' '.join(cmd)}")
        raise SystemExit(error.returncode) from error
    except KeyboardInterrupt:
        raise SystemExit(130) from None


def extract_python_exe() -> str:
    """Return the interpreter running the uv-installed CLI."""
    return sys.executable


def extract_isaacsim_path(*, required: bool = True) -> Path | None:
    """Find the Isaac Sim installation path.

    Args:
        required: When ``True`` (default), exit the process if Isaac Sim
            cannot be found.  When ``False``, return ``None`` instead.
    """
    # Use the sym-link path to Isaac Sim directory.
    isaacsim_path = DEFAULT_ISAAC_SIM_PATH
    # If above path is not available, try to find the path using python.
    if not isaacsim_path.exists():
        # Use the current interpreter to probe for isaacsim — avoids a recursive extract_python_exe call.
        # Retrieve the path importing isaac sim and getting the environment path.
        try:
            result = subprocess.run(
                [sys.executable, "-c", "import isaacsim"],
                capture_output=True,
                text=True,
                check=False,
                # avoid EULA prompt
                stdin=subprocess.DEVNULL,
            )
            if result.returncode == 0:
                # Helper to print env var.
                cmd = [sys.executable, "-c", "import isaacsim; import os; print(os.environ['ISAAC_PATH'])"]
                res = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    # avoid EULA prompt
                    stdin=subprocess.DEVNULL,
                )
                if res.returncode == 0:
                    output = res.stdout.strip()
                    if output:
                        isaacsim_path = Path(output)
        except Exception:
            pass

    if not isaacsim_path.exists():
        if not required:
            return None
        print_error(f"Unable to find the Isaac Sim directory: '{isaacsim_path}'")
        print("\tThis could be due to the following reasons:")
        print("\t1. The CLI is not running in the intended uv environment.")
        print("\t2. Isaac Sim package is not installed.")
        print(f"\t3. Isaac Sim directory is not available at the default path: {DEFAULT_ISAAC_SIM_PATH}")
        sys.exit(1)

    return isaacsim_path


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
