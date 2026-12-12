# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import yaml

from docker import container as container_cli
from docker.utils import ContainerInterface, volume_mounts

DOCKER_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def container_context(tmp_path: Path) -> Path:
    """Create the environment file needed by the container interface."""
    (tmp_path / ".env.base").write_text(
        "\n".join(
            (
                "BASE_IMAGE=ubuntu:24.04",
                "DOCKER_ISAACLAB_PATH=/workspace/isaaclab",
                "DOCKER_USER_HOME=/home/isaaclab",
            )
        ),
        encoding="utf-8",
    )
    (tmp_path / ".isaac-lab-docker-history").touch()
    return tmp_path


@pytest.fixture
def make_interface(container_context: Path) -> Callable[[str], ContainerInterface]:
    """Create container interfaces without persisting a state file."""

    def _make(profile: str) -> ContainerInterface:
        return ContainerInterface(context_dir=container_context, profile=profile, statefile=MagicMock())

    return _make


@pytest.mark.parametrize("pull", [False, True])
def test_build_uses_base_environment(
    make_interface: Callable[[str], ContainerInterface],
    monkeypatch: pytest.MonkeyPatch,
    pull: bool,
):
    """Build the base profile with its environment and optional parent refresh."""
    run = MagicMock(return_value=Namespace(returncode=0))
    monkeypatch.setattr("docker.utils.container_interface.subprocess.run", run)
    interface = make_interface("base")

    interface.build(pull=pull)

    assert interface.add_env_files == ["--env-file", ".env.base"]
    assert [call.args[0] for call in run.call_args_list] == [
        ["docker", "compose", "--file", "docker-compose.yaml", "--profile", "base", "--env-file", ".env.base", "build"]
        + (["--pull"] if pull else [])
        + ["isaac-lab-base"]
    ]
    assert interface.dot_vars["DOCKER_USER_HOME"] == "/home/isaaclab"


def test_base_start_runs_only_compose_up(
    make_interface: Callable[[str], ContainerInterface], monkeypatch: pytest.MonkeyPatch
):
    """Starting the base profile lets Compose build it during ``up``."""
    run = MagicMock()
    run.return_value.returncode = 0
    monkeypatch.setattr("docker.utils.container_interface.subprocess.run", run)

    make_interface("base").start()

    assert [call.args[0] for call in run.call_args_list] == [
        [
            "docker",
            "compose",
            "--file",
            "docker-compose.yaml",
            "--profile",
            "base",
            "--env-file",
            ".env.base",
            "up",
            "--detach",
            "--build",
            "--remove-orphans",
        ]
    ]


def test_enter_and_stop_target_profile_container(
    make_interface: Callable[[str], ContainerInterface], monkeypatch: pytest.MonkeyPatch
):
    """Enter and stop use the profile service name, environment, and display."""
    interface = make_interface("base")
    run = MagicMock()
    run.return_value.returncode = 0
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.setattr("docker.utils.container_interface.subprocess.run", run)
    monkeypatch.setattr(interface, "is_container_running", MagicMock(return_value=True))

    interface.enter()
    interface.stop()

    stop_command = [
        "docker",
        "compose",
        "--file",
        "docker-compose.yaml",
        "--profile",
        "base",
        "--env-file",
        ".env.base",
        "down",
    ]
    assert [call.args[0] for call in run.call_args_list] == [
        ["docker", "exec", "--interactive", "--tty", "-e", "DISPLAY=:99", "isaac-lab-base", "bash"],
        stop_command,
    ]


@pytest.mark.parametrize(
    "containers",
    [[], ["isaac-lab-base"], ["isaac-lab-base", "isaac-lab-custom"], ["isaac-lab-custom"]],
)
def test_volume_cleanup_requires_exclusive_project_container(make_interface, monkeypatch, containers):
    """An absent profile cannot delete another profile's stopped data; shared containers block cleanup."""
    run = MagicMock(return_value=Namespace(returncode=0, stdout="\n".join(containers)))
    monkeypatch.setattr("docker.utils.container_interface.subprocess.run", run)
    interface = make_interface("base")

    if len(containers) > 1:
        with pytest.raises(RuntimeError, match="Refusing project-wide volume cleanup"):
            interface.stop(remove_volumes=True)
    else:
        interface.stop(remove_volumes=True)

    commands = [call.args[0] for call in run.call_args_list]
    cleanup = [command for command in commands if "--volumes" in command]
    assert len(cleanup) == (1 if containers == ["isaac-lab-base"] else 0)


def test_x11_overlay_covers_every_profile():
    """Compose merges the X11 override by service name, so each profile needs an entry."""
    overlay = yaml.safe_load((DOCKER_DIR / "x11.yaml").read_text(encoding="utf-8"))

    assert set(overlay["services"]) == {"isaac-lab-base"}
    for name, service in overlay["services"].items():
        assert "DISPLAY" in service["environment"], name
        assert any("X11-unix" in mount["source"] for mount in service["volumes"]), name


def test_cli_merges_x11_overlay_before_start(monkeypatch: pytest.MonkeyPatch):
    """The CLI merges the X11 overlay before starting a container."""
    interface = MagicMock()
    interface.profile = "base"
    interface.add_yamls = ["--file", "docker-compose.yaml"]
    interface.environ = {}
    monkeypatch.setattr(container_cli, "ContainerInterface", MagicMock(return_value=interface))
    monkeypatch.setattr(container_cli.shutil, "which", MagicMock(return_value="/usr/bin/docker"))
    monkeypatch.setattr(
        container_cli.x11_utils,
        "x11_check",
        MagicMock(return_value=(["--file", "x11.yaml"], {"DISPLAY": ":0"})),
    )
    args = Namespace(
        command="start",
        profile="base",
        files=None,
        env_files=None,
        suffix=None,
        info=False,
    )

    container_cli.main(args)

    assert interface.add_yamls == ["--file", "docker-compose.yaml", "--file", "x11.yaml"]
    assert interface.environ["DISPLAY"] == ":0"
    interface.start.assert_called_once_with()


def test_compose_service_uses_owned_paths():
    """The Compose service builds the base Dockerfile and mounts only its owned paths."""
    compose = yaml.safe_load((DOCKER_DIR / "docker-compose.yaml").read_text(encoding="utf-8"))
    service = compose["services"]["isaac-lab-base"]

    assert service["profiles"] == ["base"]
    assert service["env_file"] == ".env.base"
    assert service["build"]["dockerfile"] == "docker/Dockerfile.base"
    assert service["image"] == "isaac-lab-base${DOCKER_NAME_SUFFIX-}"
    assert service["container_name"] == "isaac-lab-base${DOCKER_NAME_SUFFIX-}"
    assert "environment" not in service
    assert service["volumes"] == compose["x-default-isaac-lab-volumes"]


def test_volume_targets_resolve_owned_image_paths(monkeypatch: pytest.MonkeyPatch):
    """The Compose volume list resolves the paths prepared by the Dockerfile."""
    monkeypatch.setenv("DOCKER_ISAACLAB_PATH", "/workspace/isaaclab")
    monkeypatch.setenv("DOCKER_USER_HOME", "/home/isaaclab")

    targets = volume_mounts.resolved_targets(DOCKER_DIR / "docker-compose.yaml")

    assert targets == [
        "/home/isaaclab/.cache/uv",
        "/home/isaaclab/.cache/warp",
        "/workspace/isaaclab/docs/_build",
        "/workspace/isaaclab/logs",
        "/workspace/isaaclab/data_storage",
    ]
