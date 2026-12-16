# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the distribution build and license policy without downloading images."""

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"
_JOB = yaml.safe_load((_WORKFLOWS / "license-check.yaml").read_text(encoding="utf-8"))["jobs"]["docker-license-check"]
_STEPS = {step["name"]: step for step in _JOB["steps"] if "name" in step}
_IMAGE_ID = "sha256:" + "1" * 64


def test_kitless_distribution_builds(tmp_path: Path) -> None:
    """Every published platform gets a separate local runtime build and report, without Isaac Sim config."""
    publisher = yaml.safe_load((_WORKFLOWS / "publish-images.yaml").read_text(encoding="utf-8"))
    images = publisher["jobs"]["build-and-push-images"]["strategy"]["matrix"]["image"]
    kitless = next(image for image in images if image["key"] == "kitless")
    matrix = _JOB["strategy"]["matrix"]["include"]
    platforms = {row["platform"] for row in matrix if row["image"] == "kitless"}
    assert platforms == set(kitless["platforms"].split(","))
    assert len({row["artifact"] for row in matrix}) == len(matrix)

    parent = "nvcr.io/example/ubuntu:24.04@sha256:" + "b" * 64
    dockerfile = tmp_path / kitless["dockerfile"]
    dockerfile.parent.mkdir()
    dockerfile.write_text(f"ARG BASE_IMAGE_ARG={parent}\n", encoding="utf-8")
    tags = set()
    for platform in platforms:
        output = tmp_path / "output"
        output.write_text("", encoding="utf-8")
        env = dict(
            os.environ,
            GITHUB_OUTPUT=str(output),
            GITHUB_SHA="a" * 40,
            GITHUB_RUN_ID="123",
            GITHUB_RUN_ATTEMPT="1",
            IMAGE_KIND="kitless",
            PLATFORM=platform,
        )
        subprocess.run(["bash", "-ec", _STEPS["Load image configuration"]["run"]], cwd=tmp_path, env=env, check=True)
        config = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
        assert config["base_image"] == parent
        tag = config["image_tag"]
        tags.add(tag)
        script = 'docker() { printf "%s\\n" "$@"; }\n' + _STEPS["Build kitless distribution image"]["run"]
        result = subprocess.run(
            ["bash", "-ec", script],
            cwd=tmp_path,
            env={**env, "IMAGE_TAG": tag},
            text=True,
            capture_output=True,
            check=True,
        )
        args = result.stdout.splitlines()
        assert args[:2] == ["buildx", "build"]
        assert args[args.index("--platform") + 1] == platform
        assert args[args.index("--file") + 1] == kitless["dockerfile"]
        assert args[args.index("--tag") + 1] == tag
        assert "--load" in args and "--push" not in args and "--target" not in args
        assert not any(arg.startswith("BASE_IMAGE_ARG=") for arg in args)
        assert "ISAACLAB_PATH_ARG=/workspace/isaaclab" in args
        assert kitless["build_args"].split()[-1] in args
    assert len(tags) == len(platforms)


@pytest.fixture
def report() -> dict:
    """Minimal Trivy image report with a system package and a Python distribution."""
    return {
        "Metadata": {
            "OS": {"Family": "ubuntu", "Name": "24.04"},
            "ImageID": _IMAGE_ID,
            "ImageConfig": {"os": "linux", "architecture": "amd64"},
        },
        "Results": [
            {"Class": "os-pkgs", "Packages": [{"Name": "tool", "Version": "1"}]},
            {"Class": "lang-pkgs", "Target": "Python", "Packages": [{"Name": "lib", "Version": "2", "FilePath": "b"}]},
            {"Class": "license", "Target": "OS Packages", "Licenses": [{"PkgName": "tool", "Name": "MIT"}]},
            {
                "Class": "license",
                "Target": "Python",
                "Licenses": [{"PkgName": "lib", "Name": "BSD-3-Clause", "FilePath": "b"}],
            },
        ],
    }


def _check(
    tmp_path: Path, report: dict, image: str = "kitless", exceptions: tuple[dict, ...] = ()
) -> subprocess.CompletedProcess[str]:
    workflows = tmp_path / ".github/workflows"
    workflows.mkdir(parents=True, exist_ok=True)
    (workflows / "license-exceptions.json").write_text(json.dumps(exceptions), encoding="utf-8")
    (tmp_path / "trivy-isaaclab-licenses.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "bundled-components.tsv").touch()
    (tmp_path / "image-identity.txt").touch()
    return subprocess.run(
        ["bash", "-ec", _STEPS["Check licenses against policy and exceptions"]["run"]],
        cwd=tmp_path,
        env=dict(
            os.environ,
            IMAGE_KIND=image,
            IMAGE_ID=_IMAGE_ID,
            PLATFORM="linux/amd64",
            GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
        ),
        capture_output=True,
        text=True,
    )


def test_only_base_can_inherit_a_license(tmp_path: Path, report: dict) -> None:
    """Even a matching baseline on disk cannot exempt Ubuntu packages in the kitless image."""
    report["Results"][2]["Licenses"][0]["Name"] = "GPL-3.0-only"
    (tmp_path / "trivy-isaacsim-licenses.json").write_text(json.dumps(report), encoding="utf-8")
    base = _check(tmp_path, report, image="base")
    assert base.returncode == 0, base.stderr
    kitless = _check(tmp_path, report)
    assert kitless.returncode == 1 and "OS Packages | tool | 1 | GPL-3.0-only" in kitless.stdout


def test_kitless_requires_the_built_image(tmp_path: Path, report: dict) -> None:
    """A valid report from another image must not pass for this build."""
    result = _check(tmp_path, report)
    assert result.returncode == 0, result.stderr
    report["Metadata"]["ImageID"] = "sha256:" + "2" * 64
    result = _check(tmp_path, report)
    assert result.returncode == 1 and _IMAGE_ID in result.stdout


@pytest.mark.parametrize(("inventory", "package"), [("os-pkgs", "ffmpeg"), ("lang-pkgs", "imageio-ffmpeg")])
def test_ffmpeg_outside_runtime_paths_fails(tmp_path: Path, report: dict, inventory: str, package: str) -> None:
    """A clean executable and import probe cannot clear a prohibited package elsewhere in the image."""
    group = next(row for row in report["Results"] if row["Class"] == inventory)
    group["Packages"].append({"Name": package, "Version": "1"})
    (tmp_path / "trivy-isaaclab-licenses.json").write_text(json.dumps(report), encoding="utf-8")
    script = "docker() { return 0; }\n" + _STEPS["Verify standalone FFmpeg is not distributed"]["run"]
    result = subprocess.run(
        ["bash", "-ec", script],
        cwd=tmp_path,
        env=dict(os.environ, IMAGE_KIND="kitless", IMAGE_TAG="test:local", PLATFORM="linux/amd64"),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1 and package in result.stdout


@pytest.mark.parametrize(("inventory", "target"), [("os-pkgs", "OS Packages"), ("lang-pkgs", "Python")])
def test_empty_inventory_fails(tmp_path: Path, report: dict, inventory: str, target: str) -> None:
    """An empty package group must not pass just because Trivy found other dependencies."""
    (tmp_path / "trivy-isaacsim-licenses.json").write_text(json.dumps(report), encoding="utf-8")
    next(row for row in report["Results"] if row["Class"] == inventory)["Packages"] = []
    next(row for row in report["Results"] if row["Class"] == "license" and row["Target"] == target)["Licenses"] = []
    report["Results"].append({"Class": "lang-pkgs", "Target": "Node.js", "Packages": [{"Name": "other"}]})
    result = _check(tmp_path, report)
    assert result.returncode == 1 and inventory in result.stdout


def test_new_version_is_not_inherited(tmp_path: Path, report: dict) -> None:
    """A second copy of the same package at another path needs its own review."""
    python = report["Results"][1]
    licenses = report["Results"][3]["Licenses"]
    licenses[0]["Name"] = "GPL-3.0-only"
    (tmp_path / "trivy-isaacsim-licenses.json").write_text(json.dumps(report), encoding="utf-8")
    python["Packages"].insert(0, {"Name": "lib", "Version": "1", "FilePath": "a"})
    licenses.append({"PkgName": "lib", "Name": "GPL-3.0-only", "FilePath": "a"})
    result = _check(tmp_path, report, image="base")
    assert result.returncode == 1 and "Python | lib | 1 | GPL-3.0-only" in result.stdout
    assert "Python | lib | 2 |" not in result.stdout


def test_static_lgpl_requires_consistent_relinking_declaration(tmp_path: Path, report: dict) -> None:
    """An implicit or contradictory linkage cannot bypass the static LGPL obligations."""
    (tmp_path / "trivy-isaacsim-licenses.json").write_text(json.dumps(report), encoding="utf-8")
    report["Results"][3]["Licenses"][0]["Name"] = "LGPL-2.1-only"
    exception = {
        "package": "lib",
        "package_type": "Python",
        "license": "LGPL-2.1-only",
        "usage": "runtime_dependency",
        "interaction": "same_process_static",
    }
    result = _check(tmp_path, report, exceptions=(exception,))
    assert result.returncode == 1 and "relinking materials" in result.stdout
    exception.update(relinking_materials="objects", relinking_instructions="README")
    result = _check(tmp_path, report, exceptions=(exception,))
    assert result.returncode == 0, result.stderr
    exception["linkage"] = "dynamic"
    result = _check(tmp_path, report, exceptions=(exception,))
    assert result.returncode == 1 and "contradicts" in result.stdout
