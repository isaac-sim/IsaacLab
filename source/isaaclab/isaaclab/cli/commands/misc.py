# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Misc commands"""

import argparse
import os
import shutil
from pathlib import Path

from ..utils import (
    ISAACLAB_ROOT,
    print_error,
    print_info,
    run_command,
    run_python_command,
)


def command_new(new_args: list[str]) -> None:
    """Create a new external project or internal task from template (-n).

    Args:
        new_args: Arguments forwarded to the template generator CLI.
    """

    print_info("Running template generator...")
    cli_script = ISAACLAB_ROOT / "tools" / "template" / "cli.py"
    run_python_command(cli_script, new_args, check=True)


def command_test(test_args: list[str]) -> None:
    """Run pytest for Isaac Lab tests (-t).

    Args:
        test_args: Additional pytest arguments.
    """
    run_python_command("-m", ["pytest", str(ISAACLAB_ROOT / "tools")] + test_args, check=True)


def command_editor(editor_args: list[str], project_dir: Path | None = None) -> None:
    """Generate editor settings and import paths for a workspace.

    Args:
        editor_args: Editor setup command arguments.
        project_dir: Workspace root. Defaults to the current directory.
    """
    parser = argparse.ArgumentParser(prog="isaaclab --editor", description="Set up editor paths and settings.")
    parser.add_argument("--verbose", action="store_true", help="Print discovered extension paths.")
    args = parser.parse_args(editor_args)

    from ...utils.editor import setup_editor

    print_info("Setting up editor paths and settings...")
    try:
        setup_editor(project_dir or Path.cwd(), verbose=args.verbose)
    except ValueError as error:
        parser.error(str(error))


def command_build_docs(multi_version: bool = False) -> None:
    """Build the documentation using the repository's uv environment.

    Args:
        multi_version: Build all selected Git refs and a root redirect instead of the current checkout.
            ``DOCS_DEFAULT_REF`` selects the redirect target, defaulting to ``main``.
    """
    print_info("Building documentation...")
    docs_dir = ISAACLAB_ROOT / "docs"

    uv_exe = shutil.which("uv")
    if uv_exe is None:
        print_error("uv could not be found. Please install uv and try again.")
        print_error("https://docs.astral.sh/uv/getting-started/installation/")
        raise SystemExit(1)

    out_dir = docs_dir / "_build"
    cmd = [uv_exe, "run", "--extra", "dev", "--"]
    if multi_version:
        default_ref = os.getenv("DOCS_DEFAULT_REF", "main")
        run_command(cmd + ["sphinx-multiversion", ".", str(out_dir), "--jobs=auto"], cwd=docs_dir)
        if not (out_dir / default_ref / "index.html").is_file():
            print_error(f"Default docs ref '{default_ref}' was not built. Fetch the Git refs or set DOCS_DEFAULT_REF.")
            raise SystemExit(1)
        run_command(
            cmd + ["python", str(ISAACLAB_ROOT / "tools" / "docs" / "pin_historical_versions.py"), str(out_dir)],
            cwd=docs_dir,
        )
        template = (docs_dir / "_redirect" / "index.html").read_text(encoding="utf-8")
        (out_dir / "index.html").write_text(template.replace("__DOCS_DEFAULT_REF__", default_ref), encoding="utf-8")
    else:
        out_dir /= "current"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        run_command(
            cmd
            + [
                "python",
                "-m",
                "sphinx",
                "-W",
                "--keep-going",
                "-j",
                "auto",
                "-b",
                "html",
                "-d",
                str(out_dir / ".doctrees"),
                ".",
                str(out_dir),
            ],
            cwd=docs_dir,
        )

    index_path = out_dir / "index.html"
    print_info(f"Documentation built at {index_path}")
    print_info(f"Open {index_path} in a browser.")


def command_run_docker(args: list[str]) -> None:
    """Run the docker container helper script (docker/container.py).

    Args:
        args: Arguments forwarded to ``docker/container.py``.
    """
    script_path = ISAACLAB_ROOT / "docker" / "container.py"
    print_info(f"Running docker utility script from: {script_path}")
    run_python_command(script_path, args, check=True)
