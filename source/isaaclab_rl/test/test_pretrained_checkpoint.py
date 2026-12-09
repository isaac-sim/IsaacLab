# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for backend-aware pretrained checkpoint paths."""

from pathlib import Path

import pytest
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
    ("workflow", "algorithm", "env_cfg", "expected"),
    [
        ("skrl", "MAPPO", DirectMARLEnvCfg(), None),
        ("skrl", "ppo", _EnvCfg(), None),
        ("skrl", None, DirectMARLEnvCfg(), None),
        ("skrl", "IPPO", DirectMARLEnvCfg(), "ippo"),
        ("skrl", "PPO", DirectMARLEnvCfg(), "ppo"),
        ("rsl_rl", "ppo", DirectMARLEnvCfg(), None),
    ],
)
def test_get_pretrained_checkpoint_algorithm_qualifies_only_non_default_algorithms(
    workflow, algorithm, env_cfg, expected
):
    """Test that the algorithm the published checkpoints were trained with keeps the unqualified name."""
    assert pretrained_checkpoint.get_pretrained_checkpoint_algorithm(workflow, algorithm, env_cfg) == expected


@pytest.mark.parametrize(
    ("algorithm", "filename"),
    [
        (None, "Isaac-Shadow-Handover-Direct_physx_none_skrl.pt"),
        ("ippo", "Isaac-Shadow-Handover-Direct_physx_none_ippo_skrl.pt"),
    ],
)
def test_pretrained_checkpoint_publish_and_play_paths_agree_on_algorithm(
    monkeypatch: pytest.MonkeyPatch, algorithm: str | None, filename: str
):
    """Test that a checkpoint is published under the name playback fetches for the same algorithm."""
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")
    monkeypatch.setattr(
        pretrained_checkpoint, "PRETRAINED_CHECKPOINT_PATH", "omniverse://IsaacLab/PretrainedCheckpoints"
    )
    args = ("skrl", "Isaac-Shadow-Handover-Direct", "physx", "none")

    publish_path = pretrained_checkpoint.get_pretrained_checkpoint_publish_path(*args, algorithm=algorithm)
    published_path = pretrained_checkpoint.get_published_pretrained_checkpoint_path(*args, algorithm=algorithm)

    assert publish_path == published_path == f"omniverse://IsaacLab/PretrainedCheckpoints/skrl/{filename}"


def test_get_pretrained_checkpoint_filename_rejects_algorithm_for_legacy_layout():
    """Test that legacy checkpoints cannot be qualified by algorithm."""
    with pytest.raises(ValueError, match="backend-aware"):
        pretrained_checkpoint.get_pretrained_checkpoint_filename("skrl", "Isaac-Cartpole", algorithm="ippo")


def test_resolve_published_checkpoint_reports_unpublished_algorithm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Test that playing a non-default algorithm never falls back to the default algorithm's checkpoint."""
    from isaaclab_rl.entrypoints.common import resolve_published_checkpoint

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pretrained_checkpoint, "ISAACLAB_NUCLEUS_DIR", "omniverse://IsaacLab")
    requested = []

    def _retrieve_file_path(remote_path: str, download_dir: str) -> str:
        requested.append(remote_path)
        raise FileNotFoundError(f"Unable to find the file: {remote_path}")

    monkeypatch.setattr(pretrained_checkpoint, "retrieve_file_path", _retrieve_file_path)

    path = resolve_published_checkpoint("skrl", "Isaac-Shadow-Handover-Direct", DirectMARLEnvCfg(), "ippo")

    assert path is None
    assert requested == [
        "omniverse://IsaacLab/PretrainedCheckpoints/skrl/Isaac-Shadow-Handover-Direct_physx_none_ippo_skrl.pt"
    ]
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
