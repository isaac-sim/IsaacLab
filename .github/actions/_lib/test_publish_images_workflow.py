# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise the image publisher's matrix and Bash steps without contacting a registry."""

import re
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOW = Path(__file__).resolve().parents[2] / "workflows/publish-images.yaml"
_SHA = "a" * 40
_LAB = "registry.example/isaac-lab"
_SIM = "registry.example/isaac-sim"
_PIN = "6.3@sha256:" + "b" * 64
_LAB_ONLY = {"isaaclab_image_name": _LAB}
_CONFIG = {**_LAB_ONLY, "isaacsim_image_name": _SIM, "isaacsim_image_tag": _PIN}

# The target tag is unpublished. The pinned base supports just one architecture,
# so falling back to its manifest is distinguishable from the kitless platforms.
_COMMANDS = r"""
git() { [ "$*" = "rev-parse HEAD" ] && echo "$CHECKOUT_SHA"; }
docker() {
  case "$1 $2" in
    "manifest inspect") return 1 ;;
    "buildx imagetools")
      echo "$4" > inspected-base
      echo '{"manifests":[{"platform":{"os":"linux","architecture":"arm64"}}]}'
      ;;
    "buildx build") printf '%s\n' "$@" > build-args ;;
    *) return 1 ;;
  esac
}
"""


@pytest.mark.parametrize(
    ("branch", "image", "has_dockerfile"),
    [("main", "base", True), ("release/older", "kitless", False), ("topic", "kitless", True)],
)
def test_skip_before_config_and_setup(tmp_path: Path, branch: str, image: str, has_dockerfile: bool) -> None:
    result, ran = _run_publish(tmp_path, branch, image, _LAB_ONLY, has_dockerfile=has_dockerfile)
    assert result.returncode == 0, result.stdout + result.stderr
    assert ran == ["Checkout Code", "Check publish eligibility"]


@pytest.mark.parametrize(
    ("branch", "image", "config", "tags"),
    [
        (
            "main",
            "kitless",
            _LAB_ONLY,
            ["latest-main-kitless", f"latest-main-{_SHA}-kitless", "latest-develop-kitless"],
        ),
        ("develop", "kitless", _CONFIG, ["latest-develop-kitless", f"latest-develop-{_SHA}-kitless"]),
        (
            "release/3.1.0",
            "kitless",
            {**_LAB_ONLY, "isaacsim_image_name": "", "isaacsim_image_tag": ""},
            ["latest-release-3.1.0-kitless", f"latest-release-3.1.0-{_SHA}-kitless"],
        ),
        ("release/3.0.0", "base", _CONFIG, ["latest-release-3.0.0", f"latest-release-3.0.0-{_SHA}"]),
        ("release/3.1.0", "base", _CONFIG, ["latest-release-3.1.0", f"latest-release-3.1.0-{_SHA}"]),
    ],
)
def test_publish(tmp_path: Path, branch: str, image: str, config: dict[str, str], tags: list[str]) -> None:
    result, ran = _run_publish(tmp_path, branch, image, config)
    assert result.returncode == 0, result.stdout + result.stderr
    assert {"Set up QEMU", "Set up Docker Buildx", "Login to NGC"} <= set(ran)
    args = (tmp_path / "build-args").read_text().splitlines()
    assert "--push" in args
    assert args[args.index("-f") + 1] == f"docker/Dockerfile.{image}"
    assert [args[i + 1] for i, arg in enumerate(args) if arg == "-t"] == [f"{_LAB}:{tag}" for tag in tags]

    platforms = args[args.index("--platform") + 1]
    if image == "kitless":
        assert platforms == "linux/amd64,linux/arm64"
        assert "IsaacSim base image:" not in result.stdout
        assert not (tmp_path / "inspected-base").exists()
        assert not any("ISAACSIM_" in arg for arg in args)
    else:
        assert platforms == "linux/arm64"
        assert (tmp_path / "inspected-base").read_text().strip() == f"{_SIM}:{_PIN}"
        assert f"ISAACSIM_BASE_IMAGE_ARG={_SIM}" in args
        assert f"ISAACSIM_VERSION_ARG={_PIN}" in args
        assert "ISAACSIM_ROOT_PATH_ARG=/isaac-sim" in args


@pytest.mark.parametrize(
    ("branch", "image", "config", "missing"),
    [
        ("main", "kitless", {}, "isaaclab_image_name"),
        ("release/3.0.0", "base", {**_CONFIG, "isaaclab_image_name": ""}, "isaaclab_image_name"),
        ("release/3.0.0", "base", {**_LAB_ONLY, "isaacsim_image_tag": _PIN}, "isaacsim_image_name"),
        ("release/3.1.0", "base", {**_LAB_ONLY, "isaacsim_image_name": _SIM}, "isaacsim_image_tag"),
    ],
)
def test_missing_required_config(tmp_path: Path, branch: str, image: str, config: dict[str, str], missing: str) -> None:
    result, ran = _run_publish(tmp_path, branch, image, config)
    assert result.returncode != 0
    assert "::error::" in result.stdout and missing in result.stdout
    assert ran[-1] == "Load branch config"


def test_kitless_requires_explicit_platforms(tmp_path: Path) -> None:
    result, _ = _run_publish(tmp_path, "main", "kitless", _CONFIG, platforms="")
    assert result.returncode != 0
    assert "::error::" in result.stdout and "platforms" in result.stdout
    assert not (tmp_path / "inspected-base").exists()


def _run_publish(
    tmp_path: Path,
    branch: str,
    image: str,
    config: dict[str, str],
    *,
    has_dockerfile: bool = True,
    platforms: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    job = yaml.safe_load(_WORKFLOW.read_text())["jobs"]["build-and-push-images"]
    entry = next(item for item in job["strategy"]["matrix"]["image"] if item["key"] == image)
    if platforms is not None:
        entry["platforms"] = platforms
    if has_dockerfile:
        (tmp_path / "docker").mkdir()
        (tmp_path / f"docker/Dockerfile.{image}").touch()
    config_file = tmp_path / ".github/workflows/config.yaml"
    config_file.parent.mkdir(parents=True)
    config_file.write_text(yaml.safe_dump(config))

    values = {"matrix.branch": branch, **{f"matrix.image.{key}": value for key, value in entry.items()}}

    def expand(text: str) -> str:
        return re.sub(r"\$\{\{\s*([\w.]+)\s*}}", lambda match: values.get(match[1], ""), text)

    output = tmp_path / "github-output"
    env = {"CHECKOUT_SHA": _SHA, "GITHUB_OUTPUT": str(output), "NGC_API_KEY": ""}
    env.update({key: expand(value) for key, value in job["env"].items()})
    ran = []
    for step in job["steps"]:
        # The publisher gates steps with a single Actions output comparison.
        if "if" in step:
            key, operator, expected = shlex.split(step["if"])
            assert operator == "=="
            if values.get(key) != expected:
                continue
        ran.append(step["name"])
        if "run" not in step:
            continue
        output.write_text("")
        step_env = {key: expand(value) for key, value in step.get("env", {}).items()}
        result = subprocess.run(
            ["bash", "-e", "-c", _COMMANDS + expand(step["run"])],
            cwd=tmp_path,
            env=env | step_env,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            break
        for line in output.read_text().splitlines():
            name, value = line.split("=", 1)
            values[f"steps.{step['id']}.outputs.{name}"] = value
    return result, ran
