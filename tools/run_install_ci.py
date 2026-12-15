#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run Isaac Lab installation tests in fresh uv environments.

Examples:

    uv run --no-project --with pytest python tools/run_install_ci.py native -- -m resolve
    uv run --no-project --with pytest python tools/run_install_ci.py native --build-wheel -- --run-gpu
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# Controls whether run_cmd() streams output by default.
stream_output: bool = False


def run_cmd(
    args: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 600,
    check: bool = True,
    stream: bool | None = None,
) -> subprocess.CompletedProcess:
    """Run a command, merging *env* into the current environment.

    Args:
        args: Command and arguments to run.
        cwd: Working directory for the subprocess.
        env: Extra environment variables merged into the current environment.
        timeout: Timeout in seconds.
        check: Raise CalledProcessError on non-zero exit.
        stream: When True, stream stdout/stderr to the console in
            real time instead of capturing them.

    Returns:
        The CompletedProcess; raises CalledProcessError when *check* is
        True and return code != 0.
    """
    if stream is None:
        stream = stream_output
    merged_env = {**os.environ, **(env or {})}
    cmd_str = " ".join(str(a) for a in args)
    if stream:
        sys.stdout.write(f"[COMMAND] {cmd_str}\n")
        sys.stdout.flush()
        t0 = time.monotonic()
        proc = subprocess.Popen(
            [str(a) for a in args],
            cwd=str(cwd) if cwd else None,
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines: list[str] = []
        try:
            for line in proc.stdout:
                lines.append(line)
                sys.stdout.write(line)
                sys.stdout.flush()
        except Exception:
            proc.kill()
            raise
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        elapsed = time.monotonic() - t0
        sys.stdout.write(f"[{elapsed:.1f}s]\n")
        sys.stdout.flush()
        result = subprocess.CompletedProcess(
            args=proc.args,
            returncode=proc.returncode,
            stdout="".join(lines),
            stderr="",
        )
        if check and result.returncode != 0:
            raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
        return result
    return subprocess.run(
        [str(a) for a in args],
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=check,
    )


def _find_repo_root() -> Path:
    """Walk up from CWD or this file to find the repo root."""
    for anchor in [Path.cwd(), Path(__file__).resolve().parent]:
        for parent in [anchor] + list(anchor.parents):
            if (parent / "uv.lock").is_file() and (parent / "source" / "isaaclab").is_dir():
                return parent
    raise FileNotFoundError("Could not locate IsaacLab repository root")


def _build_isaaclab_wheel(repo_root: Path, debug: bool = False) -> Path:
    """Build the isaaclab wheel via ``tools/wheel_builder/build.sh`` and return its path.

    Used by ``--build-wheel`` so callers (CI or local dev) don't have to pre-build the
    wheel out-of-band before invoking the install_ci runner. Tests consume the wheel
    via the existing ``ISAACLAB_WHEEL`` env var / ``wheel`` session fixture.

    Output is captured and discarded by default to avoid spamming CI logs with thousands of
    setuptools / pip lines. Pass ``debug=True`` (via the runner's ``--debug`` flag) to stream
    the build output live. On failure the captured output is dumped regardless.
    """
    build_script = repo_root / "tools" / "wheel_builder" / "build.sh"
    dist_dir = repo_root / "tools" / "wheel_builder" / "build" / "dist"
    mode = "verbose" if debug else "quiet; pass --debug for full output"
    print(f"[BUILD-WHEEL] running {build_script} ({mode})")
    t0 = time.monotonic()
    result = run_cmd(["bash", str(build_script)], cwd=repo_root, timeout=900, check=False, stream=debug)
    if result.returncode != 0:
        if not debug:
            sys.stdout.write(result.stdout or "")
            if result.stderr:
                sys.stderr.write(result.stderr)
        raise RuntimeError(f"tools/wheel_builder/build.sh failed (rc={result.returncode})")
    wheels = sorted(dist_dir.glob("isaaclab-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly 1 wheel in {dist_dir}, found: {wheels}")
    elapsed = time.monotonic() - t0
    print(f"[BUILD-WHEEL] built {wheels[0]} ({elapsed:.1f}s)")
    return wheels[0]


def _maybe_build_wheel(args: argparse.Namespace, repo_root: Path) -> None:
    """If ``--build-wheel`` was given, build the wheel and populate ``args.wheel``."""
    if not getattr(args, "build_wheel", False):
        return
    if args.wheel:
        raise SystemExit("--build-wheel is mutually exclusive with --wheel")
    args.wheel = str(_build_isaaclab_wheel(repo_root, debug=getattr(args, "debug", False)))


def _cmd_native(args: argparse.Namespace) -> int:
    """Run tests directly on the host OS."""

    repo_root = _find_repo_root()
    test_dir = repo_root / "source" / "isaaclab" / "test" / "install_ci"

    _maybe_build_wheel(args, repo_root)

    env = os.environ.copy()
    if args.wheel:
        env["ISAACLAB_WHEEL"] = str(Path(args.wheel).resolve())

    pytest_args = args.pytest_args or ["--tb=short"]
    cmd = [sys.executable, "-m", "pytest"] + pytest_args

    print(f"[COMMAND] {' '.join(cmd)}")

    t0 = time.monotonic()
    ret = subprocess.call(cmd, cwd=str(test_dir), env=env)
    elapsed = time.monotonic() - t0
    print(f"[{elapsed:.1f}s]")
    return ret


# CLI


def main() -> int:
    """Run the installation tests with optional arguments forwarded to pytest after ``--``."""
    parser = argparse.ArgumentParser(description="Isaac Lab installation CI test runner")
    sub = parser.add_subparsers(dest="mode", required=True)

    # native subcommand
    native_p = sub.add_parser("native", help="Run tests directly on the host OS")
    native_p.add_argument("--wheel", type=str, default=None, help="Path to pre-built isaaclab wheel file")
    native_p.add_argument(
        "--build-wheel",
        action="store_true",
        help="Build the isaaclab wheel via tools/wheel_builder/build.sh and pass it to tests (sets --wheel)",
    )
    native_p.add_argument(
        "--debug",
        action="store_true",
        help="Stream wheel-build output live instead of capturing it silently (default: quiet)",
    )
    native_p.add_argument("pytest_args", nargs="*", help="Arguments forwarded to pytest (use -- to separate)")

    # If '--' is in sys.argv, split there so pytest args are captured correctly
    argv = sys.argv[1:]
    if "--" in argv:
        split_idx = argv.index("--")
        our_args = argv[:split_idx]
        pytest_extra = argv[split_idx + 1 :]
    else:
        our_args = argv
        pytest_extra = []

    args = parser.parse_args(our_args)

    # Merge any args after '--' into pytest_args
    if pytest_extra:
        args.pytest_args = (args.pytest_args or []) + pytest_extra

    return _cmd_native(args)


if __name__ == "__main__":
    raise SystemExit(main())
