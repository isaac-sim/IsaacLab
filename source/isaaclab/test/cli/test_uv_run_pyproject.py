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


def test_published_wheel_docs_cover_one_off_and_managed_uv_workflows(source_checkout_root: Path):
    """Published workflows must cover isolated execution and a persistent uv project."""
    docs = (source_checkout_root / "docs/source/isaaclab/installation.rst").read_text(encoding="utf-8")
    published_docs = docs.split("Installing the published wheel", maxsplit=1)[1].split("Optional extras", maxsplit=1)[0]
    project_docs = published_docs.split("uv project dependency", maxsplit=1)[1].split(
        "Standalone uv environment", maxsplit=1
    )[0]
    windows_docs = published_docs.split("Windows (x86_64)", maxsplit=1)[1].split("Linux (aarch64)", maxsplit=1)[0]

    assert "uvx --index https://pypi.nvidia.com" in published_docs
    assert '--from "isaaclab==3.0.0"' in published_docs
    assert "--torch-backend cu130" in published_docs
    assert "uv init --python 3.12 my_isaaclab_project" in project_docs
    assert project_docs.count("--index-strategy unsafe-best-match") == 2
    assert "--index pytorch-cu130=https://download.pytorch.org/whl/cu130" in project_docs
    assert "torch==2.11.0 torchvision==0.26.0" in project_docs
    assert "--index nvidia=https://pypi.nvidia.com" in project_docs
    assert "isaaclab==3.0.0" in {line.strip() for line in project_docs.splitlines()}
    assert "git+" not in published_docs
    assert "[tool.uv.sources]" not in published_docs
    assert "--torch-backend cu130" in windows_docs


def test_uv_run_exposes_centralized_feature_extras(source_checkout_root: Path):
    """The root project centralizes optional third-party deps into named extras."""
    optional_dependencies = _root_pyproject(source_checkout_root)["project"]["optional-dependencies"]

    # Feature extras a user can activate with ``uv run --extra``.
    expected_extras = {
        "test",
        "dev",
        "sb3",
        "skrl",
        "skrl-jax",
        "rl-games",
        "wandb",
        "rsl-rl",
        "viser",
        "rerun",
        "ov",
        "ovphysx",
        "ovrtx",
        "mimic",
        "teleop",
        "importers",
        "rlinf",
        "tetrahedralization",
        "all",
    }
    assert expected_extras <= set(optional_dependencies)

    # The Newton viewer GUI is part of the base install, so there is no ``newton`` extra.
    assert "newton" not in optional_dependencies
    assert "rtx" not in optional_dependencies

    # Concrete third-party deps live in the extras (not subpackage self-references).
    # ``ov`` installs both Omniverse backends and ``ovstage``, which both backends need.
    # The single-backend ``ovphysx`` / ``ovrtx`` extras are checked against the pinned versions below.
    assert any(dep.startswith("skrl") for dep in optional_dependencies["skrl"])
    assert any(dep.startswith("jax[cuda13]") for dep in optional_dependencies["skrl-jax"])
    assert any(dep.startswith("skrl[jax]") for dep in optional_dependencies["skrl-jax"])
    assert any(dep.startswith("ovphysx") for dep in optional_dependencies["ov"])
    assert any(dep.startswith("ovrtx") for dep in optional_dependencies["ov"])
    assert any(dep.startswith("ovstage") for dep in optional_dependencies["ov"])


def test_all_extra_aggregates_curated_ov_rl_and_visualizer_extras(source_checkout_root: Path):
    """``all`` aggregates only the curated OV, RL, and visualizer extras."""
    optional = _root_pyproject(source_checkout_root)["project"]["optional-dependencies"]

    assert len(optional["all"]) == 1
    aggregated = set(re.fullmatch(r"isaaclab-dev\[(.+)\]", optional["all"][0]).group(1).split(","))
    assert aggregated == {"ov", "sb3", "skrl", "rl-games", "rsl-rl", "viser", "rerun"}

    reachable = aggregated | {"ovphysx", "ovrtx"}

    assert set(optional) - reachable - {"all"} == {
        "rlinf",
        "torchrl",
        "skrl-jax",
        "isaacsim",
        "importers",
        "mimic",
        "teleop",
        "ovxr",
        "tetrahedralization",
        "video",
        "optix",
        "fovi",
        "newton-neural",
        "leapp",
        "wandb",
        "test",
        "dev",
    }


def test_tetrahedralization_is_explicit_extra_only(source_checkout_root: Path):
    """TetWild and its visualization stack are installed only when requested."""
    project = _root_pyproject(source_checkout_root)["project"]
    optional = project["optional-dependencies"]

    assert not any(dep.startswith("pytetwild") for dep in project["dependencies"])
    assert optional["tetrahedralization"] == ["pytetwild[all]>=0.3.0,<0.4"]
    # No other extra pulls PyTetWild in transitively, including the aggregate ``all``.
    for name, deps in optional.items():
        if name == "tetrahedralization":
            continue
        assert not any("tetrahedralization" in dep or dep.startswith("pytetwild") for dep in deps)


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

    # Newton owns the MuJoCo Warp dependency. One override reconciles Isaac Sim's older exact pin.
    assert any(package["name"] == "mujoco-warp" for package in newton["optional-dependencies"]["sim"])
    assert not any(requirement.startswith("mujoco-warp") for requirement in dependencies)
    mjwarp_overrides = [requirement for requirement in overrides if requirement.startswith("mujoco-warp")]
    assert mjwarp_overrides == ["mujoco-warp~=4.1.0"]

    # The official CUDA 12 wheels keep conditional graph compilation compatible with CI drivers.
    warp_pins = {requirement for requirement in dependencies if requirement.startswith("warp-lang @ ")}
    assert warp_pins == {requirement for requirement in overrides if requirement.startswith("warp-lang @ ")}
    warp_packages = [package for package in lock["package"] if package["name"] == "warp-lang"]
    assert {package["version"] for package in warp_packages} == {versions["warp"]}
    assert {package["source"]["url"] for package in warp_packages} == {
        requirement.split(" @ ")[1].split(" ; ")[0] for requirement in warp_pins
    }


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
    and briefly away from the standalone importers. The remaining dependency overrides reconcile
    packages whose Isaac Sim pins lag the standalone stack. The importers install beside Isaac Sim
    without displacing it: the two distributions share no files, and Kit serves ``isaacsim.asset``
    from its extension roots either way.
    """
    tool_uv = _root_pyproject(source_checkout_root)["tool"]["uv"]

    assert "conflicts" not in tool_uv
    assert "websockets>=17.3" in tool_uv["override-dependencies"]
    assert "fsspec>=2026.6.0" in tool_uv["override-dependencies"]
    assert "packaging>=20,<27" in tool_uv["override-dependencies"]
    assert "urllib3>=2.8.0" in tool_uv["override-dependencies"]
    assert "scipy>=1.18.0" in tool_uv["override-dependencies"]


def test_rl_games_aiohttp_requirement_uses_security_floor(source_checkout_root: Path):
    """The aggregate RL extra must reject vulnerable aiohttp versions."""
    optional = _root_pyproject(source_checkout_root)["project"]["optional-dependencies"]
    aiohttp = next(Requirement(dependency) for dependency in optional["rl-games"] if dependency.startswith("aiohttp"))

    assert Version("3.14.2") not in aiohttp.specifier
    assert Version("3.14.3") in aiohttp.specifier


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
