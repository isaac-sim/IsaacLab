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


def is_arm() -> bool:
    """Check if the architecture is ARM (likely Mac)."""
    machine = platform.machine().lower()
    return "aarch64" in machine or "arm64" in machine


def _colorize(text: str, color: str, stream: IO[str]) -> str:
    """Colorize bit of text, if the stream supports colors or colors aren't disabled.

    Args:
        text: Text to colorize.
        color: ANSI color code prefix.
        stream: Output stream used to detectcolor support.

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


def _print_debug_env(prefix: str, env: dict[str, str] | None) -> None:
    """
    Print the environment for debugging purpose.
    Only prints the vars that are added, changed or removed vs the os.environ.

    Args:
        prefix: Prefix identifying the caller function in debug output.
        env: Environment to compare against os.environ.
    """

    if env is None:
        print_debug(f"{prefix}: ENV: <os.environ>")
        return

    current_env = os.environ
    env_added = {key: value for key, value in env.items() if key not in current_env}
    env_changed = {
        key: {"from": current_env[key], "to": value}
        for key, value in env.items()
        if key in current_env and current_env[key] != value
    }
    env_removed = [key for key in current_env if key not in env]

    if not env_added and not env_changed and not env_removed:
        print_debug(f"{prefix}: ENV: <os.environ>")
        return

    if env_added:
        print_debug(f"{prefix}: ENV added: {env_added}")
    if env_changed:
        print_debug(f"{prefix}: ENV changed: {env_changed}")
    if env_removed:
        print_debug(f"{prefix}: ENV removed: {env_removed}")


_CMD_METACHARACTERS = frozenset("<>|&^")


def _escape_for_cmd_exe(cmd: list[str] | tuple[str, ...]) -> str | list[str]:
    """Build the ``cmd.exe`` command line for a .bat/.cmd call; return other commands unchanged.

    The line is returned as a string because :func:`subprocess.list2cmdline` would escape its quotes
    as ``\\"``, which cmd.exe does not understand. ``/s`` makes cmd.exe strip only the outer quote pair.

    Args with whitespace or ``"`` are double-quoted with inner quotes doubled, which keeps
    cmd.exe's quote state in step and reaches the program as one argument. Metacharacters
    ``< > | & ^`` in other args are caret-escaped rather than quoted, so pip receives
    ``setuptools<82.0.0`` without literal quotes.
    """
    exe = str(cmd[0]).lower()
    if not (exe.endswith(".bat") or exe.endswith(".cmd")):
        return list(cmd)

    parts: list[str] = []
    for arg in cmd:
        s = str(arg)
        if " " in s or "\t" in s or '"' in s:
            parts.append('"' + s.replace('"', '""') + '"')
        else:
            parts.append("".join(f"^{c}" if c in _CMD_METACHARACTERS else c for c in s))
    return f'cmd.exe /s /c "{" ".join(parts)}"'


def run_command(
    cmd: str | list[str] | tuple[str, ...],
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    shell: bool = False,
    check: bool = True,
    stdout: int | IO[str] | None = None,
    stderr: int | IO[str] | None = None,
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Run a command in a subprocess.

    Args:
        cmd: Command to execute.
        cwd: Working directory for the subprocess.
        env: Environment variables for the subprocess.
        shell: Whether to run the command through the shell.
        check: Whether to raise on non-zero exit code.
        stdout: Standard output stream or redirection target.
        stderr: Standard error stream or redirection target.
        **kwargs: Additional keyword arguments forwarded to ``subprocess.run``.

    Returns:
        Result object returned by ``subprocess.run``.
    """

    if cwd is None:
        cwd = ISAACLAB_ROOT

    command_str = " ".join(str(part) for part in cmd) if isinstance(cmd, (list, tuple)) else str(cmd)

    print_debug(f'run_command(): CWD: "{cwd}"')
    print_debug(f'run_command(): CMD: "{command_str}"')
    _print_debug_env("run_command()", env)

    # On Windows, .bat/.cmd files run through one prebuilt cmd.exe command line.
    if isinstance(cmd, (list, tuple)) and is_windows():
        cmd = _escape_for_cmd_exe(cmd)

    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            env=env,
            shell=shell,
            check=check,
            stdout=stdout,
            stderr=stderr,
            **kwargs,
        )
    except subprocess.CalledProcessError as error:
        print_error(f'Command failed with code {error.returncode}: "{command_str}"')
        sys.exit(error.returncode)
    except KeyboardInterrupt:
        sys.exit(130)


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


def _aarch64_libgomp_env(env: dict[str, str] | None) -> dict[str, str] | None:
    """Preload the system OpenMP runtime for python subprocesses on Linux aarch64.

    The torch wheel bundles its own libgomp, which conflicts with libraries that load the
    system one. Preloading the system ``/lib/*/libgomp.so.1`` here makes first runs through
    the CLI work without exporting LD_PRELOAD by hand.
    Returns the env unchanged on other platforms, without a system libgomp, or when every
    such path is already preloaded.
    """
    if platform.system() != "Linux" or platform.machine().lower() not in ("aarch64", "arm64"):
        return env
    merged = dict(os.environ if env is None else env)
    preload = [entry for entry in merged.get("LD_PRELOAD", "").split(":") if entry]
    missing = [path for path in sorted(glob.glob("/lib/*/libgomp.so.1")) if path not in preload]
    if not missing:
        return env
    merged["LD_PRELOAD"] = ":".join(missing + preload)
    return merged


def run_python_command(
    script_or_module: str | Path,
    args: list[str],
    is_module: bool = False,
    env: dict[str, str] | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[Any]:
    """Run a python script or module using the resolved Python executable.

    Args:
        script_or_module: Script path or module name to execute.
        args: Additional arguments.
        is_module: Whether to execute script_or_module as a module (``python -m``).
        env: Environment for the subprocess. Uses current environment if ``None``.
        check: Whether to raise ``CalledProcessError`` on non-zero exit codes.

    Returns:
        [subprocess.CompletedProcess] Result returned by ``subprocess.run``.
    """

    python_exe = extract_python_exe()
    cmd = [python_exe]

    if is_module:
        cmd.append("-m")
    else:
        script_or_module = _PYTHON_SCRIPT_ALIASES.get(str(script_or_module), script_or_module)

    cmd.append(str(script_or_module))
    cmd.extend(args)

    command_str = " ".join(str(part) for part in cmd)

    print_debug(f'run_python_command(): CWD: "{os.getcwd()}"')
    print_debug(f'run_python_command(): CMD: "{command_str}"')

    return run_command(
        cmd,
        cwd=os.getcwd(),
        env=_aarch64_libgomp_env(env),
        check=check,
    )
