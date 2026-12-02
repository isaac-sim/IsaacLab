# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the root pyproject metadata used by the ``uv run`` workflow."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import tomllib
from packaging.requirements import Requirement
from packaging.version import Version

pytestmark = pytest.mark.unit


def _root_pyproject(source_checkout_root: Path) -> dict:
    """Load the root development ``pyproject.toml``."""
    with (source_checkout_root / "pyproject.toml").open("rb") as f:
        return tomllib.load(f)


def test_uv_run_extra_names_match_documented_workflow(source_checkout_root: Path):
    """Docs must only reference ``uv run --extra`` names that pyproject defines."""
    repo_root = source_checkout_root
    docs = (repo_root / "docs/source/isaaclab/installation.rst").read_text(encoding="utf-8")
    documented_extras = set(re.findall(r"--extra\s+([A-Za-z0-9_-]+)", docs))
    optional_dependencies = _root_pyproject(source_checkout_root)["project"]["optional-dependencies"]

    assert documented_extras
    assert documented_extras <= set(optional_dependencies)


def test_all_extra_aggregates_curated_ov_rl_and_visualizer_extras(source_checkout_root: Path):
    """``all`` aggregates only the curated OV, RL, and visualizer extras, never Kit or heavy opt-in stacks."""
    project = _root_pyproject(source_checkout_root)["project"]
    optional = project["optional-dependencies"]

    assert len(optional["all"]) == 1
    aggregated = set(re.fullmatch(r"isaaclab-dev\[(.+)\]", optional["all"][0]).group(1).split(","))
    assert aggregated == {"ov", "sb3", "skrl", "rl-games", "rsl-rl", "viser", "rerun"}
    assert aggregated <= set(optional)
    assert not aggregated & {"isaacsim", "teleop", "dev", "test", "tetrahedralization"}

    # TetWild and its visualization stack are installed only through their own extra, never transitively.
    assert not any(dep.startswith("pytetwild") for dep in project["dependencies"])
    assert optional["tetrahedralization"] == ["pytetwild[all]>=0.3.0,<0.4"]
    for name, deps in optional.items():
        if name != "tetrahedralization":
            assert not any("tetrahedralization" in dep or dep.startswith("pytetwild") for dep in deps), name


@pytest.mark.pr
def test_version_single_source_matches_literal_pins(source_checkout_root: Path):
    """``[tool.isaaclab.versions]`` is the single source for externally-pinned versions.

    TOML cannot interpolate, so the literal pins in ``[project.dependencies]``,
    ``[project.optional-dependencies]``, and ``[tool.uv].override-dependencies`` must
    mirror the table exactly. This test fails if any of them drift apart.
    """
    pyproject = _root_pyproject(source_checkout_root)
    versions = pyproject["tool"]["isaaclab"]["versions"]
    dependencies = pyproject["project"]["dependencies"]
    optional = pyproject["project"]["optional-dependencies"]
    overrides = pyproject["tool"]["uv"]["override-dependencies"]

    # Isaac Sim requirement mirrors the table; the extra is the only place the wheel is pinned.
    assert f"isaacsim[all,extscache]=={versions['isaacsim']}" in optional["isaacsim"]

    # OV extras mirror the table. Table values may be an exact version ("1.2.3",
    # mirrored as ``pkg==1.2.3``) or a range spec (">=1.2.3", mirrored as ``pkg>=1.2.3``).
    def spec(package: str) -> str:
        value = versions[package]
        return f"{package}=={value}" if value[0].isdigit() else f"{package}{value}"

    assert spec("ovphysx") in optional["ovphysx"]
    assert spec("ovrtx") in optional["ovrtx"]
    assert spec("ovstage") in optional["ovphysx"]
    assert spec("ovstage") in optional["ovrtx"]

    # CI installs OVRTX through a generic pip-package input (a bare ``pip install
    # ovrtx`` ignores this ceiling). Each such install must therefore be pinned:
    # either by carrying the literal range, or by referencing the ``resolve-ov-pins``
    # action output, which reads the pin from this same table. Never a bare ``ovrtx``.
    build_workflow = (source_checkout_root / ".github/workflows/build.yaml").read_text(encoding="utf-8")
    assert all(pin == spec("ovphysx") for pin in re.findall(r"ovphysx==[\w.+]+", build_workflow))
    ovrtx_install_lines = [
        line.strip() for line in build_workflow.splitlines() if "extra-pip-packages:" in line and "ovrtx" in line
    ]
    assert ovrtx_install_lines
    assert all(spec("ovrtx") in line or "steps.ov_pins.outputs.ovrtx" in line for line in ovrtx_install_lines)

    # Direct torch-stack pins apply to both source and wheel installations.
    for package in ("torch", "torchvision"):
        assert f"{package}=={versions[package]}" in dependencies

    # Newton source and wheel installations use the locked commit until its next release.
    lock = tomllib.loads((source_checkout_root / "uv.lock").read_text(encoding="utf-8"))
    newton = next(package for package in lock["package"] if package["name"] == "newton")
    assert newton["version"] == versions["newton"]
    commit = newton["source"]["git"].rsplit("#", 1)[1]
    newton_spec = f"newton[sim] @ git+https://github.com/newton-physics/newton.git@{commit}"
    assert newton_spec in dependencies
    assert f"{newton_spec} ; extra != 'optix'" in overrides
    assert f"{newton_spec.replace('[sim]', '[sim,optix]')} ; extra == 'optix'" in overrides

    # warp-lang is a core dependency whose table value may be an exact pin
    # ("1.2.3" -> ``==``) or a range (">=1.2.3" -> mirrored verbatim).
    warp_value = versions["warp"]
    warp_spec = f"warp-lang=={warp_value}" if warp_value[0].isdigit() else f"warp-lang{warp_value}"
    assert warp_spec in dependencies


@pytest.mark.pr
def test_public_ov_packages_use_public_pypi_index(source_checkout_root: Path):
    """Public OV packages must not resolve from the NVIDIA package index."""
    pyproject = _root_pyproject(source_checkout_root)
    indexes = {index.get("name"): index for index in pyproject["tool"]["uv"]["index"]}
    sources = pyproject["tool"]["uv"]["sources"]

    assert indexes["pypi-public"] == {
        "name": "pypi-public",
        "url": "https://pypi.org/simple",
        "explicit": True,
    }
    for package in ("ovstorage", "ovphysx", "ovrtx", "ovstage"):
        assert sources[package] == {"index": "pypi-public"}


def test_uv_run_declares_no_extra_conflicts(source_checkout_root: Path):
    """No extra is forked: every combination resolves into a single environment.

    ``[tool.uv].conflicts`` used to fork ``isaacsim`` / ``teleop`` away from the OV runtimes,
    and briefly away from the standalone importers.
    """
    tool_uv = _root_pyproject(source_checkout_root)["tool"]["uv"]

    assert "conflicts" not in tool_uv


@pytest.mark.pr
def test_uv_overrides_keep_security_and_crash_floors(source_checkout_root: Path):
    """Overrides lifting Isaac Sim's pins past known-bad releases must not be dropped.

    urllib3 >= 2.8.0 guards GHSA-vxq7-64xx-v4gw; scipy >= 1.18.0 avoids the OpenBLAS crash on concurrent fork.
    The others widen caps that would otherwise make torch, Isaac Sim and CloudXR unresolvable together.
    """
    overrides = _root_pyproject(source_checkout_root)["tool"]["uv"]["override-dependencies"]

    for floor in ("urllib3>=2.8.0", "scipy>=1.18.0", "websockets>=17.3", "fsspec>=2026.6.0", "packaging>=20,<27"):
        assert floor in overrides


@pytest.mark.pr
def test_rl_games_aiohttp_requirement_uses_security_floor(source_checkout_root: Path):
    """The aggregate RL extra must reject vulnerable aiohttp versions."""
    optional = _root_pyproject(source_checkout_root)["project"]["optional-dependencies"]
    aiohttp = next(Requirement(dependency) for dependency in optional["rl-games"] if dependency.startswith("aiohttp"))

    assert Version("3.14.2") not in aiohttp.specifier
    assert Version("3.14.3") in aiohttp.specifier


@pytest.mark.pr
def test_uv_run_isaacsim_is_an_opt_in_extra(source_checkout_root: Path):
    """Isaac Sim is never a base dependency, but it is a real workspace extra.

    PhysX/Isaac Sim must stay out of ``[project.dependencies]`` so the bare ``uv run``
    keeps working without Kit, while still being an ``optional-dependencies`` entry so
    ``uv run --extra isaacsim`` resolves.
    """
    pyproject = _root_pyproject(source_checkout_root)
    project = pyproject["project"]
    base_dependency_names = {re.split(r"[\s<>=!~\[;]", dep, maxsplit=1)[0] for dep in project["dependencies"]}

    # PhysX/Isaac Sim is opt-in, never installed by the bare ``uv run``.
    assert "isaacsim" not in base_dependency_names
    # ...but it is a workspace extra so ``uv run --extra isaacsim`` works.
    assert "isaacsim" in project["optional-dependencies"]
    assert any(dep.startswith("isaacsim[") for dep in project["optional-dependencies"]["isaacsim"])
    # The legacy wheel-only table is gone (isaacsim now lives in the extras).
    assert "wheel-extras" not in pyproject.get("tool", {}).get("isaaclab", {})


def test_uv_run_teleop_extra_excludes_isaacsim(source_checkout_root: Path):
    """``teleop`` carries the teleop stack only; Isaac Sim stays its own extra.

    XR teleop needs the Kit XR runtime, but environments that already provide Kit (the
    container images) must not install a second copy of it. Users who need the wheel run
    ``--extra teleop,isaacsim``.
    """
    optional_dependencies = _root_pyproject(source_checkout_root)["project"]["optional-dependencies"]
    teleop = optional_dependencies["teleop"]

    assert not any(dep.startswith("isaacsim") for dep in teleop)
    assert any(dep.startswith("isaacsim[all,extscache]==") for dep in optional_dependencies["isaacsim"])
    # record_demos.py imports isaaclab_mimic at module level; robomimic stays in ``mimic``.
    assert "isaaclab-mimic" in teleop
    assert not any(dep.startswith("robomimic") for dep in teleop)


def test_uv_run_base_dependencies_cover_newton_rsl_rl_training(source_checkout_root: Path):
    """The documented bare ``uv run isaaclab train`` command needs Newton and RSL-RL in core."""
    dependencies = _root_pyproject(source_checkout_root)["project"]["dependencies"]

    # Newton is the default physics engine and RSL-RL the default training library,
    # so both ship as core third-party requirements (not opt-in extras).
    assert any(dep.startswith("newton[sim]") for dep in dependencies)
    assert any(dep.startswith("rsl-rl-lib") for dep in dependencies)


def test_uv_run_uses_managed_python(source_checkout_root: Path):
    """Avoid building the project venv from conda Python and its older C++ runtime."""
    tool_uv = _root_pyproject(source_checkout_root)["tool"]["uv"]

    assert tool_uv["python-preference"] == "only-managed"
