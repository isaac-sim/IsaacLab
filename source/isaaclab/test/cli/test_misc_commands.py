# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for miscellaneous Isaac Lab CLI commands."""

import json
import shlex
import subprocess
import sys
from unittest import mock

import pytest

import isaaclab.cli as cli
import isaaclab.cli.commands.format as formatter
import isaaclab.cli.commands.misc as misc

pytestmark = pytest.mark.unit


def test_format_checks_the_requested_files(tmp_path, monkeypatch):
    """The public CLI formats the requested scope and returns hook failures without retrying."""
    pytest.importorskip("pre_commit")
    monkeypatch.setattr(cli, "ISAACLAB_ROOT", tmp_path)
    monkeypatch.setattr(formatter, "ISAACLAB_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["isaaclab", "--format", "first.txt"])
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "hook.py").write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "with Path('runs.log').open('a') as log:\n"
        "    log.write('run\\n')\n"
        "for name in sys.argv[1:]:\n"
        "    Path(name).write_text('formatted\\n')\n",
        encoding="utf-8",
    )
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "repos:\n- repo: local\n  hooks:\n  - id: format-text\n    name: format text\n"
        f"    entry: {json.dumps(shlex.join([sys.executable, 'hook.py']))}\n"
        "    language: system\n    files: '\\.txt$'\n",
        encoding="utf-8",
    )
    for name in ("first.txt", "second.txt"):
        (tmp_path / name).write_text("unformatted\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    with pytest.raises(SystemExit) as error:
        cli.cli()
    assert error.value.code == 1
    assert (tmp_path / "runs.log").read_text(encoding="utf-8") == "run\n"
    assert (tmp_path / "first.txt").read_text(encoding="utf-8") == "formatted\n"
    assert (tmp_path / "second.txt").read_text(encoding="utf-8") == "unformatted\n"
    cli.cli()
    assert (tmp_path / "runs.log").read_text(encoding="utf-8") == "run\nrun\n"


def test_checkout_command_rejects_wheel_installation(tmp_path, monkeypatch, capsys):
    """Wheel users get checkout guidance before a development command launches or installs tools."""
    monkeypatch.setattr(cli, "ISAACLAB_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["isaaclab", "--format"])

    with mock.patch.object(cli, "command_format") as format_command, pytest.raises(SystemExit) as error:
        cli.cli()

    assert error.value.code == 2
    assert "requires an Isaac Lab source checkout" in capsys.readouterr().err
    format_command.assert_not_called()


def test_python_preserves_argv_working_directory_and_exit_status(tmp_path):
    """An old simulator installation cannot intercept Python commands."""
    linked = tmp_path / "_isaac_sim"
    linked.mkdir()
    (linked / ".isaaclab_source_build").touch()
    (linked / "python.sh").write_text("#!/bin/sh\nexit 42\n")
    (linked / "python.sh").chmod(0o755)
    (linked / "python.bat").write_text("@exit /b 42\n")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import isaaclab.paths, pathlib; isaaclab.paths.ISAACLAB_ROOT = pathlib.Path.cwd(); "
            "from isaaclab.cli import cli; cli()",
            "-p",
            "-c",
            "import os, sys; print(sys.executable, os.getcwd(), sys.argv[1], sep=chr(10)); sys.exit(7)",
            "a & b",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 7, result.stderr
    assert result.stdout.splitlines() == [sys.executable, str(tmp_path), "a & b"]


def test_build_docs_runs_sphinx_with_the_uv_dev_extra(tmp_path, monkeypatch):
    """The docs command must use the UV extra that provides Sphinx."""
    monkeypatch.setattr(misc, "ISAACLAB_ROOT", tmp_path)
    docs_dir = tmp_path / "docs"
    output_dir = docs_dir / "_build" / "current"
    output_dir.mkdir(parents=True)
    (output_dir / "removed.html").touch()
    (output_dir / ".doctrees").mkdir()
    (output_dir / ".doctrees" / "environment.pickle").touch()
    other_version = docs_dir / "_build" / "v3.0.0-EA"
    other_version.mkdir()
    (other_version / "index.html").touch()

    def check_clean_output(*args, **kwargs):
        assert not output_dir.exists()
        assert (other_version / "index.html").is_file()

    with (
        mock.patch("shutil.which", return_value="/usr/bin/uv"),
        mock.patch.object(misc, "run_command", side_effect=check_clean_output) as run_command,
    ):
        misc.command_build_docs()

    run_command.assert_called_once_with(
        [
            "/usr/bin/uv",
            "run",
            "--extra",
            "dev",
            "--",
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
            str(output_dir / ".doctrees"),
            ".",
            str(output_dir),
        ],
        cwd=docs_dir,
    )


def test_build_docs_multi_redirects_to_selected_ref(tmp_path, monkeypatch):
    """The CLI must write its root redirect to the selected built version."""
    monkeypatch.setattr(misc, "ISAACLAB_ROOT", tmp_path)
    monkeypatch.setenv("DOCS_DEFAULT_REF", "develop")
    monkeypatch.setattr("sys.argv", ["isaaclab", "--docs_multi"])
    docs_dir = tmp_path / "docs"
    output_dir = docs_dir / "_build"
    (output_dir / "develop").mkdir(parents=True)
    (output_dir / "develop" / "index.html").write_text("built docs", encoding="utf-8")
    (docs_dir / "_redirect").mkdir()
    (docs_dir / "_redirect" / "index.html").write_text(
        '<meta http-equiv="refresh" content="0; url=./__DOCS_DEFAULT_REF__/index.html">', encoding="utf-8"
    )

    with (
        mock.patch("shutil.which", return_value="/usr/bin/uv"),
        mock.patch.object(misc, "run_command") as run_command,
    ):
        cli.cli()

    assert (output_dir / "index.html").read_text(encoding="utf-8") == (
        '<meta http-equiv="refresh" content="0; url=./develop/index.html">'
    )
    assert (output_dir / "develop" / "index.html").read_text(encoding="utf-8") == "built docs"
    uv_command = ["/usr/bin/uv", "run", "--extra", "dev", "--"]
    assert run_command.call_args_list == [
        mock.call(
            uv_command + ["sphinx-multiversion", ".", str(output_dir), "--jobs=auto"],
            cwd=docs_dir,
        ),
        mock.call(
            uv_command + ["python", str(tmp_path / "tools" / "docs" / "pin_historical_versions.py"), str(output_dir)],
            cwd=docs_dir,
        ),
    ]


def test_build_docs_multi_rejects_missing_default_ref(tmp_path, monkeypatch):
    """An unbuilt redirect target must fail with guidance and leave any redirect intact."""
    monkeypatch.setattr(misc, "ISAACLAB_ROOT", tmp_path)
    monkeypatch.delenv("DOCS_DEFAULT_REF", raising=False)
    output_dir = tmp_path / "docs" / "_build"
    output_dir.mkdir(parents=True)
    redirect = output_dir / "index.html"
    redirect.write_text("previous redirect", encoding="utf-8")

    with (
        mock.patch("shutil.which", return_value="/usr/bin/uv"),
        mock.patch.object(misc, "run_command"),
        mock.patch.object(misc, "print_error") as print_error,
        pytest.raises(SystemExit, match="1"),
    ):
        misc.command_build_docs(multi_version=True)

    print_error.assert_called_once_with(
        "Default docs ref 'main' was not built. Fetch the Git refs or set DOCS_DEFAULT_REF."
    )
    assert redirect.read_text(encoding="utf-8") == "previous redirect"


def test_build_docs_explains_how_to_install_uv():
    """The docs command must fail with actionable guidance when UV is unavailable."""
    with (
        mock.patch("shutil.which", return_value=None),
        mock.patch.object(misc, "print_error") as print_error,
        pytest.raises(SystemExit, match="1"),
    ):
        misc.command_build_docs()

    assert print_error.call_args_list == [
        mock.call("uv could not be found. Please install uv and try again."),
        mock.call("https://docs.astral.sh/uv/getting-started/installation/"),
    ]
