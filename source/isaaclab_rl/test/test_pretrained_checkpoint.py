# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for backend-aware pretrained checkpoint paths."""

from pathlib import Path

import gymnasium as gym
import pytest
from gymnasium.envs.registration import EnvSpec
from isaaclab_isaacsim.physics import PhysxCfg
from isaaclab_newton.physics import (
    KaminoDVISolverCfg,
    KaminoPADMMSolverCfg,
    KaminoSCCSolverCfg,
    MJWarpSolverCfg,
    NewtonCfg,
)
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_rl.utils import pretrained_checkpoint


@configclass
class _CameraCfg:
    """Minimal camera config for renderer-backend discovery."""

    renderer_cfg: OVRTXRendererCfg | NewtonWarpRendererCfg = OVRTXRendererCfg()


@configclass
class _EnvCfg:
    """Minimal resolved environment config for backend discovery."""

    sim: SimulationCfg = SimulationCfg(physics=PhysxCfg())
    camera: _CameraCfg | None = None


def test_get_pretrained_checkpoint_filename_includes_backends():
    """Test that backend-aware filenames follow the published naming pattern."""
    filename = pretrained_checkpoint.get_pretrained_checkpoint_filename(
        "rsl_rl",
        "Isaac-Cartpole",
        "newtonmjwarp",
        "rtx",
    )

    assert filename == "Isaac-Cartpole_newtonmjwarp_rtx_rsl_rl.pt"


@pytest.mark.parametrize(
    ("workflow", "agent", "env_cfg", "expected"),
    [
        ("rsl_rl", "rsl_rl_cfg_entry_point", _EnvCfg(), None),
        ("rsl_rl", "rsl_rl_sac_cfg_entry_point", _EnvCfg(), "sac"),
        ("rsl_rl", "rsl_rl_with_symmetry_cfg_entry_point", _EnvCfg(), "with_symmetry"),
        ("skrl", "skrl_cfg_entry_point", _EnvCfg(), None),
        ("skrl", "skrl_mappo_cfg_entry_point", DirectMARLEnvCfg(), None),
        ("skrl", "skrl_ippo_cfg_entry_point", DirectMARLEnvCfg(), "ippo"),
        ("skrl", "skrl_cfg_entry_point", DirectMARLEnvCfg(), "ppo"),
    ],
)
def test_get_pretrained_checkpoint_agent_variant_qualifies_only_unpublished_agents(workflow, agent, env_cfg, expected):
    """Test that the agent configuration published checkpoints are trained with keeps the unqualified name."""
    assert pretrained_checkpoint.get_pretrained_checkpoint_agent_variant(workflow, agent, env_cfg) == expected


@pytest.mark.parametrize("resolver", ["resolve_published_checkpoint", "resolve_play_checkpoint"])
@pytest.mark.parametrize(
    ("task_name", "kwargs", "published", "expected"),
    [
        ("Isaac-Task-MDP2", {}, (), ("Isaac-Task-MDP2", "Isaac-Task")),
        ("Isaac-Task-MDP2", {}, ("Isaac-Task",), ("Isaac-Task-MDP2", "Isaac-Task")),
        ("Isaac-Task-MDP2", {}, ("Isaac-Task-MDP2", "Isaac-Task"), ("Isaac-Task-MDP2",)),
        ("Isaac-Task-MDP2", {"pretrained_checkpoint_task": "Isaac-Task-MDP2"}, ("Isaac-Task",), ("Isaac-Task-MDP2",)),
        ("Isaac-Unmigrated-MDP2", {}, (), ("Isaac-Unmigrated-MDP2",)),
    ],
)
def test_resolvers_fall_back_from_mdp2_tasks_to_the_task_they_migrate(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    resolver: str,
    task_name: str,
    kwargs: dict[str, str],
    published: tuple[str, ...],
    expected: tuple[str, ...],
) -> None:
    """Test that an MDP2 task plays its own checkpoint, else its migrated task's, unless its registration names one."""
    from isaaclab_rl.entrypoints import common

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(gym.registry, "Isaac-Task", EnvSpec("Isaac-Task", entry_point="module:Env"))
    monkeypatch.setitem(gym.registry, task_name, EnvSpec(task_name, entry_point="module:Env", kwargs=kwargs))
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")
    root = "omniverse://IsaacLab/PretrainedCheckpoints/rsl_rl"
    published_paths = {f"{root}/{name}_physx_none_rsl_rl.pt" for name in published}
    requested = []

    def _retrieve_file_path(remote_path: str, download_dir: str) -> str:
        requested.append(remote_path)
        if remote_path not in published_paths:
            raise FileNotFoundError(remote_path)
        return remote_path

    monkeypatch.setattr(pretrained_checkpoint, "retrieve_file_path", _retrieve_file_path)
    found = expected[-1] in published
    if resolver == "resolve_published_checkpoint":
        path = common.resolve_published_checkpoint("rsl_rl", task_name, _EnvCfg(), "rsl_rl_cfg_entry_point")
    elif found:
        path = common.resolve_play_checkpoint(None, "rsl_rl", task_name, _EnvCfg(), "rsl_rl_cfg_entry_point")
    else:
        with pytest.raises(FileNotFoundError):
            common.resolve_play_checkpoint(None, "rsl_rl", task_name, _EnvCfg(), "rsl_rl_cfg_entry_point")
        path = None

    assert requested == [f"{root}/{name}_physx_none_rsl_rl.pt" for name in expected]
    assert path == (requested[-1] if found else None)
    # a task looked up before another one reports nothing, so only a lookup that finds no checkpoint reports it
    assert capsys.readouterr().out.count("currently unavailable") == (0 if found else 1)


@pytest.mark.parametrize("resolver", ["resolve_published_checkpoint", "resolve_play_checkpoint"])
@pytest.mark.parametrize(
    ("workflow", "agent", "env_cfg", "filename"),
    [
        ("rsl_rl", "rsl_rl_sac_cfg_entry_point", _EnvCfg(), "Isaac-Task_physx_none_sac_rsl_rl.pt"),
        ("skrl", "skrl_ippo_cfg_entry_point", DirectMARLEnvCfg(), "Isaac-Task_physx_none_ippo_skrl.pt"),
    ],
)
def test_resolvers_never_fall_back_to_the_published_agent_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    resolver: str,
    workflow: str,
    agent: str,
    env_cfg,
    filename: str,
):
    """Test that another agent configuration reports a missing checkpoint instead of loading the published one."""
    from isaaclab_rl.entrypoints import common

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")
    requested = []

    def _retrieve_file_path(remote_path: str, download_dir: str) -> str:
        requested.append(remote_path)
        raise FileNotFoundError(f"Unable to find the file: {remote_path}")

    monkeypatch.setattr(pretrained_checkpoint, "retrieve_file_path", _retrieve_file_path)

    if resolver == "resolve_published_checkpoint":
        assert common.resolve_published_checkpoint(workflow, "Isaac-Task", env_cfg, agent) is None
    else:
        with pytest.raises(FileNotFoundError, match="No checkpoint available"):
            common.resolve_play_checkpoint(None, workflow, "Isaac-Task", env_cfg, agent)

    assert requested == [f"omniverse://IsaacLab/PretrainedCheckpoints/{workflow}/{filename}"]
    assert "A pre-trained checkpoint is currently unavailable for this task." in capsys.readouterr().out


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (("presets=depth",), ("depth",)),
        (("presets=rgb",), ()),
        (("physics=newton_mjwarp", "renderer=newton_warp"), ()),
    ],
)
def test_get_pretrained_checkpoint_preset_names_uses_non_default_domain_presets(overrides, expected):
    """Test that default aliases and typed backends do not duplicate checkpoint identity fields."""
    preset_names = pretrained_checkpoint.get_pretrained_checkpoint_preset_names(
        "Isaac-Cartpole-Camera-Direct", overrides
    )

    assert preset_names == expected


def test_get_pretrained_checkpoint_filename_preserves_legacy_layout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Test that callers omitting both backends retain the legacy filename."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["play.py", "presets=depth"])
    cached_path = Path(".pretrained_checkpoints/rl_games/Isaac-Cartpole/checkpoint.pth")
    cached_path.parent.mkdir(parents=True)
    cached_path.touch()

    assert pretrained_checkpoint.get_pretrained_checkpoint_filename("rl_games", "Isaac-Cartpole") == "checkpoint.pth"
    assert pretrained_checkpoint.get_published_pretrained_checkpoint("rl_games", "Isaac-Cartpole") == str(cached_path)
    with pytest.raises(ValueError, match="backend-aware"):
        pretrained_checkpoint.get_pretrained_checkpoint_filename("rsl_rl", "Isaac-Cartpole", agent_variant="sac")


def test_get_log_root_path_preserves_legacy_task_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Test that callers omitting both backends retain the task-specific log root."""
    monkeypatch.chdir(tmp_path)

    path = pretrained_checkpoint.get_log_root_path("rsl_rl", "Isaac-Cartpole")

    assert path == str(tmp_path / "logs" / "rsl_rl" / "Isaac-Cartpole")


def test_get_pretrained_checkpoint_filename_requires_both_backends():
    """Test that partial backend identifiers are rejected."""
    with pytest.raises(ValueError, match="must be provided together"):
        pretrained_checkpoint.get_pretrained_checkpoint_filename(
            "rsl_rl",
            "Isaac-Cartpole",
            physics_backend="newtonmjwarp",
        )


@pytest.mark.parametrize(
    "visualizer_cfgs", [[], [VisualizerCfg(backend=NewtonGLBackendCfg())]], ids=["no-visualizer", "visualizer"]
)
def test_get_pretrained_checkpoint_backend_names_identifies_physx_without_renderer(visualizer_cfgs):
    """Test backend discovery for a state-only PhysX task; a visualizer's renderer does not count."""
    env_cfg = _EnvCfg(sim=SimulationCfg(physics=PhysxCfg(), visualizer_cfgs=visualizer_cfgs))

    assert pretrained_checkpoint.get_pretrained_checkpoint_backend_names(env_cfg) == ("physx", "none")


def test_get_pretrained_checkpoint_backend_names_identifies_newton_renderer():
    """Test backend discovery for a Newton task using the Newton renderer."""
    env_cfg = _EnvCfg(
        sim=SimulationCfg(physics=NewtonCfg(solver_cfg=MJWarpSolverCfg())),
        camera=_CameraCfg(renderer_cfg=NewtonWarpRendererCfg()),
    )

    assert pretrained_checkpoint.get_pretrained_checkpoint_backend_names(env_cfg) == ("newtonmjwarp", "newton")


@pytest.mark.parametrize(
    "solver_cfg, expected",
    [
        (MJWarpSolverCfg(), "newtonmjwarp"),
        (KaminoPADMMSolverCfg(), "newtonkaminopadmm"),
        (KaminoSCCSolverCfg(), "newtonkaminodvi"),
    ],
)
def test_get_pretrained_checkpoint_backend_names_names_each_newton_solver(solver_cfg, expected):
    """Test that each Newton solver gets its own checkpoint name rather than being mislabeled as MJWarp."""
    env_cfg = _EnvCfg(sim=SimulationCfg(physics=NewtonCfg(solver_cfg=solver_cfg)))

    assert pretrained_checkpoint.get_pretrained_checkpoint_backend_names(env_cfg) == (expected, "none")


def test_get_pretrained_checkpoint_backend_names_preserves_deprecated_kamino_solver_name() -> None:
    """Test that legacy Kamino configurations still identify the same checkpoints."""
    with pytest.warns(DeprecationWarning, match="KaminoSCCSolverCfg"):
        solver_cfg = KaminoDVISolverCfg()
    env_cfg = _EnvCfg(sim=SimulationCfg(physics=NewtonCfg(solver_cfg=solver_cfg)))

    assert pretrained_checkpoint.get_pretrained_checkpoint_backend_names(env_cfg) == ("newtonkaminodvi", "none")


def test_get_pretrained_checkpoint_backend_names_identifies_rtx_renderer():
    """Test backend discovery for a PhysX task using RTX rendering."""
    env_cfg = _EnvCfg(camera=_CameraCfg(renderer_cfg=OVRTXRendererCfg()))

    assert pretrained_checkpoint.get_pretrained_checkpoint_backend_names(env_cfg) == ("physx", "rtx")


def test_get_published_pretrained_checkpoint_path_uses_flat_workflow_directory(monkeypatch: pytest.MonkeyPatch):
    """Test that backend-aware published checkpoints are flat within the workflow directory."""
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")

    path = pretrained_checkpoint.get_published_pretrained_checkpoint_path(
        "skrl",
        "Isaac-Shadow-Handover-Direct",
        "newtonmjwarp",
        "none",
    )

    assert path == (
        "omniverse://IsaacLab/PretrainedCheckpoints/skrl/Isaac-Shadow-Handover-Direct_newtonmjwarp_none_skrl.pt"
    )


def test_get_pretrained_checkpoint_publish_path_uses_flat_workflow_directory(monkeypatch: pytest.MonkeyPatch):
    """Test that backend-aware uploads target the same flat layout used for downloads."""
    monkeypatch.setattr(
        pretrained_checkpoint, "PRETRAINED_CHECKPOINT_PATH", "omniverse://IsaacLab/PretrainedCheckpoints"
    )

    path = pretrained_checkpoint.get_pretrained_checkpoint_publish_path(
        "rsl_rl",
        "Isaac-Cartpole",
        "physx",
        "none",
    )

    assert path == "omniverse://IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Cartpole_physx_none_rsl_rl.pt"


def test_get_published_pretrained_checkpoint_downloads_to_flat_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Test that backend-aware downloads use the workflow cache directory."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")
    monkeypatch.setattr("sys.argv", ["play.py", "presets=depth"])
    retrieved = {}

    def _retrieve_file_path(remote_path: str, download_dir: str) -> str:
        retrieved["remote_path"] = remote_path
        retrieved["download_dir"] = download_dir
        destination = Path(download_dir) / Path(remote_path).name
        destination.parent.mkdir(parents=True)
        destination.touch()
        return str(destination)

    monkeypatch.setattr(pretrained_checkpoint, "retrieve_file_path", _retrieve_file_path)

    path = pretrained_checkpoint.get_published_pretrained_checkpoint(
        "rl_games",
        "Isaac-Cartpole-Camera-Direct",
        "newtonmjwarp",
        "newton",
    )

    expected_download_dir = str(Path(".pretrained_checkpoints") / "rl_games")
    filename = "Isaac-Cartpole-Camera-Direct_depth_newtonmjwarp_newton_rl_games.pth"
    assert path == str(Path(expected_download_dir) / filename)
    assert retrieved == {
        "remote_path": f"omniverse://IsaacLab/PretrainedCheckpoints/rl_games/{filename}",
        "download_dir": expected_download_dir,
    }


def test_get_published_pretrained_checkpoint_reports_unpublished_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Test that a checkpoint missing from the asset server names the location that was tried."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")

    def _retrieve_file_path(remote_path: str, download_dir: str) -> str:
        raise FileNotFoundError(f"Unable to find the file: {remote_path}")

    monkeypatch.setattr(pretrained_checkpoint, "retrieve_file_path", _retrieve_file_path)

    path = pretrained_checkpoint.get_published_pretrained_checkpoint(
        "rsl_rl",
        "Isaac-Cartpole",
        "physx",
        "none",
    )

    assert path is None
    output = capsys.readouterr().out
    assert "A pre-trained checkpoint is currently unavailable for this task." in output
    assert "omniverse://IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Cartpole_physx_none_rsl_rl.pt" in output
    assert "'physx' physics and 'none' render backends" in output


def test_get_published_pretrained_checkpoint_raises_on_unwritable_cache(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Test that a local download failure is reported instead of being reported as unavailable."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")
    cause = PermissionError(13, "Permission denied", str(tmp_path / ".pretrained_checkpoints"))

    def _retrieve_file_path(remote_path: str, download_dir: str) -> str:
        raise cause

    monkeypatch.setattr(pretrained_checkpoint, "retrieve_file_path", _retrieve_file_path)

    with pytest.raises(RuntimeError) as error:
        pretrained_checkpoint.get_published_pretrained_checkpoint("rsl_rl", "Isaac-Cartpole", "physx", "none")

    message = str(error.value)
    assert "Isaac-Cartpole_physx_none_rsl_rl.pt" in message
    assert str(tmp_path / ".pretrained_checkpoints" / "rsl_rl") in message
    assert "Permission denied" in message
    assert error.value.__cause__ is cause
