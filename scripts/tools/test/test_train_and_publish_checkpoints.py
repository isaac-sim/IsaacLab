# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the pretrained-checkpoint training utility."""

from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest

from isaaclab_tasks.utils.hydra import PresetTarget, collect_presets, enumerate_task_presets
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

from scripts.tools.train_and_publish_checkpoints import (
    CheckpointJob,
    _build_core_jobs,
    _play_command,
    _select_physics_variants,
    _training_command,
    collect_pretrained_checkpoint,
    publish_pretrained_checkpoint,
)


def test_cartpole_feature_presets_are_in_pretrained_checkpoint_matrix() -> None:
    """Every Cartpole feature policy for the preferred workflow must receive a distinct checkpoint."""
    task_spec = gym.spec("Isaac-Cartpole-Camera")
    workflow = task_spec.kwargs["default_agent"]
    agent_cfg = load_cfg_from_registry(task_spec.id, f"{workflow}_cfg_entry_point")
    feature_presets = set(collect_presets(agent_cfg)[""]) - {"default"}

    assert set(task_spec.kwargs["pretrained_checkpoint_preset_compatibility"][workflow]) == feature_presets


def test_checkpoint_preset_metadata_references_registered_variants() -> None:
    """Checkpoint declarations must name registered workflows and domain presets."""
    for task_spec in gym.registry.values():
        checkpoint_declarations = [
            (workflow, preset_names)
            for metadata_key in (
                "pretrained_checkpoint_preset_compatibility",
                "pretrained_checkpoint_training_presets",
            )
            for workflow, preset_names in task_spec.kwargs.get(metadata_key, {}).items()
        ]
        if not checkpoint_declarations:
            continue

        preset_map = enumerate_task_presets(task_spec.id) or {}
        domain_presets = set(preset_map.get(PresetTarget.DOMAIN, ()))
        for workflow, preset_names in checkpoint_declarations:
            assert f"{workflow}_cfg_entry_point" in task_spec.kwargs, (
                f"{task_spec.id}: unregistered {workflow} workflow"
            )
            assert len(preset_names) == len(set(preset_names)), (
                f"{task_spec.id}: duplicate {workflow} checkpoint preset"
            )
            assert not set(preset_names) - domain_presets, f"{task_spec.id}: unknown {workflow} checkpoint preset"


def test_build_core_jobs_skips_unsupported_preset_without_normalizing_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsupported preset-only task must not abort construction of the supported core matrix."""
    task_spec = SimpleNamespace(
        id="Isaac-Unsupported-Core-Task",
        kwargs={
            "env_cfg_entry_point": "isaaclab_tasks.core.unsupported:UnsupportedEnvCfg",
            "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.unsupported:UnsupportedAgentCfg",
        },
    )
    monkeypatch.setattr("scripts.tools.train_and_publish_checkpoints.gym.registry", {task_spec.id: task_spec})
    monkeypatch.setattr("scripts.tools.train_and_publish_checkpoints.parse_env_cfg", lambda _: object())
    monkeypatch.setattr(
        "scripts.tools.train_and_publish_checkpoints.enumerate_task_presets",
        lambda _: {PresetTarget.PHYSICS: ["newton_kamino"]},
    )
    monkeypatch.setattr(
        "scripts.tools.train_and_publish_checkpoints.get_pretrained_checkpoint_backend_names",
        lambda _: pytest.fail("preset-only tasks must not normalize their unsupported default backend"),
    )
    args = Namespace(physics_backends="physx,newtonmjwarp", render_backends="rtx,newton")

    assert _build_core_jobs(args) == []


def test_job_commands_use_uv_run_isaaclab() -> None:
    """Training and playback must use the uv-managed Isaac Lab CLI."""
    job = CheckpointJob(
        workflow="rsl_rl",
        task_name="Isaac-Test",
        physics_backend="newtonmjwarp",
        render_backend="none",
        preset_names=("depth",),
        physics_selector="newton_mjwarp",
    )
    args = Namespace(max_iterations=None, num_envs=None)

    train_command = _training_command(job, args, smoke=False)
    play_command = _play_command(job, args, "/tmp/checkpoint.pt")

    assert train_command[:4] == ["uv", "run", "isaaclab", "train"]
    assert play_command[:4] == ["uv", "run", "isaaclab", "play"]
    assert train_command[-2:] == ["physics=newton_mjwarp", "presets=depth"]
    assert play_command[-2:] == ["physics=newton_mjwarp", "presets=depth"]


def test_build_core_jobs_includes_declared_checkpoint_presets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Published and unpublished presets share a stable matrix without duplicate jobs or registry mutation."""
    task_spec = SimpleNamespace(
        id="Isaac-Test",
        kwargs={
            "env_cfg_entry_point": "isaaclab_tasks.core.test:TestEnvCfg",
            "rl_games_cfg_entry_point": "isaaclab_tasks.core.test:TestAgentCfg",
            "rsl_rl_cfg_entry_point": "isaaclab_tasks.core.test:TestAgentCfg",
            "skrl_cfg_entry_point": "isaaclab_tasks.core.test:TestAgentCfg",
            "pretrained_checkpoint_preset_compatibility": {"rl_games": ("depth",)},
            "pretrained_checkpoint_training_presets": {
                "rl_games": ("depth", "rgb"),
                "rsl_rl": ("hold",),
                "skrl": ("vision",),
            },
        },
    )
    registry_kwargs = deepcopy(task_spec.kwargs)
    monkeypatch.setattr("scripts.tools.train_and_publish_checkpoints.gym.registry", {task_spec.id: task_spec})
    monkeypatch.setattr("scripts.tools.train_and_publish_checkpoints.parse_env_cfg", lambda _: object())
    monkeypatch.setattr("scripts.tools.train_and_publish_checkpoints.enumerate_task_presets", lambda _: {})
    monkeypatch.setattr(
        "scripts.tools.train_and_publish_checkpoints.get_pretrained_checkpoint_backend_names",
        lambda _: ("physx", "rtx"),
    )
    args = Namespace(physics_backends="physx", render_backends="rtx")

    jobs = _build_core_jobs(args)

    assert [(job.workflow, job.preset_names) for job in jobs] == [
        ("rsl_rl", ()),
        ("rsl_rl", ("hold",)),
        ("rl_games", ("depth",)),
        ("rl_games", ("rgb",)),
        ("skrl", ("vision",)),
    ]
    assert task_spec.kwargs == registry_kwargs


def test_build_core_jobs_includes_franka_holding_training_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unpublished Franka holding policies remain trainable under their preset-specific checkpoint names."""
    task_spec = gym.spec("Isaac-Reach-Franka")
    monkeypatch.setattr("scripts.tools.train_and_publish_checkpoints.gym.registry", {task_spec.id: task_spec})
    args = Namespace(physics_backends="newtonmjwarp", render_backends="newton", max_iterations=None, num_envs=None)

    jobs = _build_core_jobs(args)

    assert len(jobs) == 2
    default_job, holding_job = jobs
    assert default_job.experiment_name == "Isaac-Reach-Franka_newtonmjwarp_none_rsl_rl"
    assert holding_job.experiment_name == "Isaac-Reach-Franka_hold_newtonmjwarp_none_rsl_rl"
    assert _training_command(holding_job, args, smoke=False)[-2:] == ["physics=newton_mjwarp", "presets=hold"]


def test_select_physics_variants_includes_franka_osc_newton_mjwarp() -> None:
    """The effort-limited OSC task is supported by Newton MJWarp."""
    selections = _select_physics_variants("Isaac-Reach-Franka-OSC", ["newton_mjwarp"], "physx", ["newtonmjwarp"])

    assert selections == [("newtonmjwarp", "newton_mjwarp")]


def test_select_physics_variants_selects_coupled_newton_preset() -> None:
    """Coupled tasks must publish under the MJWarp backend using their proxy preset."""
    variants = ["physx", "ovphysx", "newton_mjwarp_vbd_proxy"]

    selections = _select_physics_variants("Isaac-Test", variants, "newtonmjwarp", ["newtonmjwarp"])

    assert selections == [("newtonmjwarp", "newton_mjwarp_vbd_proxy")]


def test_select_physics_variants_does_not_fall_back_to_automatic_physx() -> None:
    """A PhysX checkpoint job must not run as OvPhysX."""
    selections = _select_physics_variants("Isaac-Test", ["physx", "ovphysx"], "physx", ["physx"])

    assert selections == []


def test_legacy_job_experiment_name_preserves_task_name() -> None:
    """Legacy jobs must keep separate experiment directories for each task."""
    job = CheckpointJob(workflow="rsl_rl", task_name="Isaac-Test")

    assert job.experiment_name == "Isaac-Test"


def test_legacy_collection_preserves_task_directory(tmp_path: Path) -> None:
    """Legacy collected checkpoints must retain their task-specific directory."""
    job = CheckpointJob(workflow="rsl_rl", task_name="Isaac-Test")

    path = collect_pretrained_checkpoint(job, str(tmp_path), dry_run=True)

    assert path == str(tmp_path / "rsl_rl" / "Isaac-Test" / "checkpoint.pt")


def test_publish_uses_collected_checkpoint_without_training_logs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Publishing a collected checkpoint must not require its original training logs."""
    job = CheckpointJob(
        workflow="rsl_rl",
        task_name="Isaac-Test",
        physics_backend="newtonmjwarp",
        render_backend="none",
        preset_names=("depth",),
    )
    collected_path = tmp_path / "rsl_rl" / "Isaac-Test_depth_newtonmjwarp_none_rsl_rl.pt"
    collected_path.parent.mkdir()
    collected_path.touch()
    args = Namespace(
        dry_run=True,
        force_publish=True,
        output_dir=str(tmp_path),
        publish_root="omniverse://checkpoints",
    )

    assert publish_pretrained_checkpoint(job, args)
    assert (
        f"Publishing {collected_path} -> omniverse://checkpoints/rsl_rl/Isaac-Test_depth_newtonmjwarp_none_rsl_rl.pt"
        in capsys.readouterr().out
    )


def test_multi_agent_core_job_keeps_default_algorithm_checkpoint_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """The MAPPO checkpoint of a multi-agent task keeps the name existing published checkpoints use."""
    task_spec = gym.spec("Isaac-Shadow-Handover-Direct")
    monkeypatch.setattr("scripts.tools.train_and_publish_checkpoints.gym.registry", {task_spec.id: task_spec})
    args = Namespace(physics_backends="newtonmjwarp", render_backends="rtx")

    (job,) = _build_core_jobs(args)

    assert (job.workflow, job.algorithm, job.checkpoint_algorithm) == ("skrl", "MAPPO", None)
    assert job.experiment_name == "Isaac-Shadow-Handover-Direct_newtonmjwarp_none_skrl"


def test_publish_qualifies_non_default_algorithm(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A non-default algorithm is published under the algorithm-qualified name playback fetches."""
    job = CheckpointJob(
        workflow="skrl",
        task_name="Isaac-Shadow-Handover-Direct",
        physics_backend="physx",
        render_backend="none",
        algorithm="IPPO",
        checkpoint_algorithm="ippo",
    )
    filename = "Isaac-Shadow-Handover-Direct_physx_none_ippo_skrl.pt"
    collected_path = tmp_path / "skrl" / filename
    collected_path.parent.mkdir()
    collected_path.touch()
    args = Namespace(dry_run=True, force_publish=True, output_dir=str(tmp_path), publish_root="omniverse://checkpoints")

    assert job.experiment_name == filename.removesuffix(".pt")
    assert publish_pretrained_checkpoint(job, args)
    assert f"Publishing {collected_path} -> omniverse://checkpoints/skrl/{filename}" in capsys.readouterr().out
