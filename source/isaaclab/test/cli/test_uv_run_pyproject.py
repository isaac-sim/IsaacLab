# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the root pyproject metadata used by the ``uv run`` workflow."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import tomllib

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

    # OV extras mirror the table. Table values may be an exact version ("1.2.3",
    # mirrored as ``pkg==1.2.3``) or a range spec (">=1.2.3", mirrored as ``pkg>=1.2.3``).
    def spec(package: str) -> str:
        value = versions[package]
        return f"{package}=={value}" if value[0].isdigit() else f"{package}{value}"

    for package in ("ovphysx", "ovrtx"):
        assert spec(package) in optional[package]
        assert spec("ovstage") in optional[package]
        assert spec(package) in optional["ov"]
    assert spec("ovstage") in optional["ov"]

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

    # Standard Warp wheels select the platform through the package index.
    assert f"warp-lang=={versions['warp']}" in dependencies
    assert not any(requirement.startswith("warp-lang") for requirement in overrides)
    warp = next(package for package in lock["package"] if package["name"] == "warp-lang")
    assert warp["version"] == versions["warp"]
    assert "registry" in warp["source"]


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

    ``[tool.uv].conflicts`` used to fork ``teleop`` away from the OV runtimes, and briefly away
    from the standalone importers.
    """
    tool_uv = _root_pyproject(source_checkout_root)["tool"]["uv"]

    assert "conflicts" not in tool_uv
    assert "websockets>=17.3" in tool_uv["override-dependencies"]
    assert "packaging>=26.3,<27" in tool_uv["override-dependencies"]


def test_uv_run_teleop_extra_keeps_robomimic_in_mimic(source_checkout_root: Path):
    """``teleop`` carries the teleop stack only."""
    optional = _root_pyproject(source_checkout_root)["project"]["optional-dependencies"]
    teleop = optional["teleop"]

    # record_demos.py imports isaaclab_mimic at module level; robomimic stays in ``mimic``.
    assert "isaaclab-mimic" in teleop
    assert not any(dep.startswith("robomimic") for dep in teleop)
    assert any(dep.startswith("robomimic") for dep in optional["mimic"])


def test_uv_run_base_dependencies_cover_newton_rsl_rl_training(source_checkout_root: Path):
    """The documented bare ``uv run isaaclab train`` command needs Newton and RSL-RL in core."""
    dependencies = _root_pyproject(source_checkout_root)["project"]["dependencies"]

    # Newton is the default physics engine and RSL-RL the default training library,
    # so both ship as core third-party requirements (not opt-in extras).
    assert any(dep.startswith("newton[sim]") for dep in dependencies)
    assert any(dep.startswith("rsl-rl-lib") for dep in dependencies)
