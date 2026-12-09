# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import ast
import inspect
import sys
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import h5py
import pytest
import torch
import warp as wp

from isaaclab.managers import DatasetExportMode, RecorderManager, RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.datasets import EpisodeData

pytestmark = pytest.mark.unit

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DummyResetRecorderTerm(RecorderTerm):
    """Dummy recorder term that records dummy data."""

    def record_pre_reset(self, env_ids: Sequence[int] | slice | None) -> tuple[str, torch.Tensor]:
        self.env_ids = env_ids
        return "record_pre_reset", torch.ones(self._env.num_envs, 2, device=self._env.device)[env_ids]

    def record_post_reset(self, env_ids: Sequence[int] | slice | None) -> tuple[str, torch.Tensor]:
        self.env_ids = env_ids
        return "record_post_reset", torch.ones(self._env.num_envs, 3, device=self._env.device)[env_ids]


class DummyStepRecorderTerm(RecorderTerm):
    """Dummy recorder term that records dummy data."""

    def record_pre_step(self) -> tuple[str | None, torch.Tensor | None]:
        return "record_pre_step", torch.ones(self._env.num_envs, 4, device=self._env.device)

    def record_post_step(self) -> tuple[str | None, torch.Tensor | None]:
        return "record_post_step", torch.ones(self._env.num_envs, 5, device=self._env.device)


@configclass
class DummyRecorderManagerCfg(RecorderManagerBaseCfg):
    """Dummy recorder configurations."""

    record_reset_term = RecorderTermCfg(class_type=DummyResetRecorderTerm)
    record_step_term = RecorderTermCfg(class_type=DummyStepRecorderTerm)

    dataset_export_mode = DatasetExportMode.EXPORT_ALL


def create_dummy_env(device: str = "cpu", num_envs: int = 3) -> ManagerBasedEnv:
    """Create a minimal environment double."""
    env = SimpleNamespace(
        num_envs=num_envs,
        device=device,
        sim=SimpleNamespace(is_playing=lambda: True),
        cfg=SimpleNamespace(
            decimation=1,
            sim=SimpleNamespace(dt=0.01, render_interval=1),
            scene=SimpleNamespace(num_envs=num_envs),
        ),
        termination_manager=SimpleNamespace(active_terms=[]),
    )
    return cast("ManagerBasedEnv", env)


def test_record(tmp_path):
    """Capture callbacks and full/partial resets preserve episode boundaries and selectors."""
    env = create_dummy_env()
    for cfg in (None, {}, RecorderManagerBaseCfg()):
        disabled = RecorderManager(cfg, env)
        assert disabled.exported_successful_episode_count == disabled.exported_failed_episode_count == 0
    cfg = DummyRecorderManagerCfg(dataset_export_dir_path=str(tmp_path), dataset_filename="dataset.hdf5")
    manager = RecorderManager(cfg, env)
    assert (tmp_path / cfg.dataset_filename).is_file()
    reset_term = manager.get_term("record_reset_term")

    for _ in range(2):
        manager.record_pre_step()
        manager.record_post_step()
    for env_id in range(env.num_envs):
        episode = manager.get_episode(env_id)
        assert episode.data["record_pre_step"].shape == (2, 4)
        assert episode.data["record_post_step"].shape == (2, 5)

    manager.set_success_to_episodes((2, 0), torch.tensor([[False], [True]]))
    assert [manager.get_episode(i).success for i in range(env.num_envs)] == [True, None, False]
    manager.record_pre_reset(slice(None))  # Capture, export and clear the completed episodes.
    assert reset_term.env_ids == slice(None)
    assert all(manager.get_episode(i).is_empty() for i in range(env.num_envs))
    manager.record_post_reset(None)
    assert reset_term.env_ids == slice(None)
    manager.reset(slice(1, None, 2))
    for env_id in range(env.num_envs):
        assert manager.get_episode(env_id).is_empty() == (env_id % 2 == 1)
    manager.record_post_reset(slice(1, None, 2))
    assert reset_term.env_ids == slice(1, None, 2)
    assert all(manager.get_episode(i).data["record_post_reset"].shape == (1, 3) for i in range(env.num_envs))
    manager.reset((2, 0))
    assert [manager.get_episode(i).is_empty() for i in range(env.num_envs)] == [True, False, True]
    manager.record_post_reset((2, 0))
    manager.record_pre_reset((2, 0), force_export_or_skip=False)
    assert [manager.get_episode(i).success for i in range(env.num_envs)] == [False, None, False]
    manager.set_success_to_episodes((), torch.empty(0, 1, dtype=torch.bool))
    manager.reset(())
    assert all(manager.get_episode(i).data["record_post_reset"].shape == (1, 3) for i in range(env.num_envs))
    manager.close()


class DummyPhysicsStepRecorderTerm(RecorderTerm):
    """Dummy recorder term that records after every physics step."""

    def record_post_physics_decimation_step(self) -> tuple[str | None, torch.Tensor | None]:
        return "record_post_physics_decimation_step", torch.ones(self._env.num_envs, 1, device=self._env.device)


def test_records_physics_steps_only_with_a_physics_step_term(tmp_path):
    """The environment keeps its decimation loop only for terms that record between physics steps."""
    cfg = DummyRecorderManagerCfg(dataset_export_dir_path=str(tmp_path), dataset_filename="dataset.hdf5")
    assert not RecorderManager(cfg, create_dummy_env()).records_physics_steps
    cfg.record_physics_term = RecorderTermCfg(class_type=DummyPhysicsStepRecorderTerm)
    assert RecorderManager(cfg, create_dummy_env()).records_physics_steps


def test_batched_episode_indices_and_ownership(monkeypatch):
    """Asynchronous resets, field cadence, growth and snapshots must preserve exact samples."""
    cfg = DummyRecorderManagerCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE, buffer_initial_capacity=2)
    manager = RecorderManager(cfg, create_dummy_env(num_envs=3))
    manager.add_to_episodes("unused", torch.empty(0, 7), [])
    assert not manager._fields
    with pytest.raises(ValueError, match="requires 3 rows"):
        manager.add_to_episodes("invalid", torch.empty(2, 7))
    assert not manager._fields
    source = torch.tensor([[1.0, -0.0], [2.0, float("nan")], [3.0, 4.0]])
    # Policies commonly collect under inference_mode, then reset/export after leaving it.
    with torch.inference_mode():
        manager.add_to_episodes("obs", {"state": source})
    wp.init()
    manager.add_to_episodes("initial_state", wp.from_torch(torch.tensor([[10], [20], [30]], dtype=torch.int32)))
    source.fill_(99)
    manager.add_to_episodes("obs/state", source)
    snapshot = manager.get_episode(1)
    assert snapshot.data["obs"]["state"][0, 0] == 2
    assert torch.isnan(snapshot.data["obs"]["state"][0, 1])
    assert torch.signbit(manager.get_episode(0).data["obs"]["state"][0, 1])
    assert snapshot.data["initial_state"].dtype == torch.int32
    assert snapshot.success is None

    manager.reset(torch.tensor([1]))
    with torch.inference_mode():
        manager.add_to_episodes("obs/state", torch.tensor([[42.0, 43.0], [52.0, 53.0]]), [2, 1])
    manager.add_to_episodes("obs/state", torch.tensor([[62.0, 63.0]]), slice(0, 1))
    assert torch.equal(manager.get_episode(1).data["obs"]["state"], torch.tensor([[52.0, 53.0]]))
    assert manager.get_episode(1).data.keys() == {"obs"}
    assert torch.equal(manager.get_episode(2).data["obs"]["state"][:, 0], torch.tensor([3.0, 99.0, 42.0]))
    assert torch.equal(manager.get_episode(0).data["obs"]["state"][:, 0], torch.tensor([1.0, 99.0, 62.0]))
    assert snapshot.data["obs"]["state"].shape == (2, 2)
    snapshot = manager.get_episode(1)
    snapshot.data["obs"]["state"].fill_(-100)
    assert manager.get_episode(1).data["obs"]["state"][0, 0] == 52

    with pytest.raises(ValueError, match="changed shape"):
        manager.add_to_episodes("obs/state", torch.zeros(3, 5))
    with pytest.raises(ValueError, match="conflicts"):
        manager.add_to_episodes("obs", torch.zeros(3, 2))
    manager.add_to_episodes("obs/state", torch.empty(0, 2), [])
    assert manager.get_episode(0).data["obs"]["state"].shape == (3, 2)

    manager.reset()
    # A new schema is allowed once every world has released this field, e.g. manual annotation.
    with torch.inference_mode():
        manager.add_to_episodes("obs/state", torch.zeros(3, 5, dtype=torch.bool))
    assert manager.get_episode(0).data["obs"]["state"].dtype == torch.bool
    manager.reset()

    def forbidden(*args, **kwargs):
        raise AssertionError("Steady-state recording must reuse storage without episode objects or host index reads")

    # Architectural/performance gate: preallocated insertion and reset need neither episode objects,
    # per-world container appends, nor device-to-host scalar reads. Export-none also stays batched.
    with monkeypatch.context() as patch:
        patch.setattr(EpisodeData, "__init__", forbidden)
        patch.setattr(torch.Tensor, "item", forbidden)
        patch.setattr(torch, "empty", forbidden)
        manager.add_to_episodes("obs/state", torch.zeros(3, 5, dtype=torch.bool))
        manager.set_success_to_episodes([0, 2], torch.tensor([[True], [False]]))
        manager.export_episodes([0, 2])
        manager.reset([1])
    assert manager.exported_successful_episode_count == 1
    assert manager.exported_failed_episode_count == 1
    assert all(manager.get_episode(i).is_empty() for i in range(3))
    manager.close()


@pytest.mark.parametrize("mode", list(DatasetExportMode))
def test_export_batched_episodes(tmp_path, mode):
    """Export modes, custom IDs, nested tensor schema and counters survive partial finalization."""
    cfg = DummyRecorderManagerCfg(dataset_export_dir_path=str(tmp_path), dataset_export_mode=mode, export_in_close=True)
    manager = RecorderManager(cfg, create_dummy_env(num_envs=3))
    values = torch.tensor([[1.0, -0.0], [2.0, float("nan")], [3.0, 4.0]])
    manager.add_to_episodes("actions", values)
    manager.add_to_episodes("obs", {"flag": torch.tensor([True, False, True])})
    manager.set_success_to_episodes(None, torch.tensor([[True], [False], [True]]))
    with pytest.raises(ValueError, match="must match"):
        manager.export_episodes([2, 1], [30])
    with pytest.raises(ValueError, match="must be unique"):
        manager.export_episodes([2, 1], [30, 30])
    manager.export_episodes(torch.tensor([2, 1]), [30, 10])
    assert manager.get_episode(1).is_empty()
    assert manager.get_episode(2).is_empty()
    assert manager.get_episode(0).success is True
    manager.export_episodes(slice(0, 1), [20])
    manager.export_episodes()  # Empty episodes do not affect counters.
    assert manager.exported_successful_episode_count == 2
    assert manager.exported_failed_episode_count == 1
    manager.close()
    if mode == DatasetExportMode.EXPORT_NONE:
        assert list(tmp_path.iterdir()) == []
        return
    with h5py.File(tmp_path / "dataset.hdf5") as file:
        expected = {"demo_30", "demo_20"}
        if mode == DatasetExportMode.EXPORT_ALL:
            expected.add("demo_10")
        assert set(file["data"]) == expected
        assert file["data/demo_20/actions"][()].tobytes() == values[0:1].numpy().tobytes()
        assert bool(file["data/demo_30/obs/flag"][0])
        assert bool(file["data/demo_20"].attrs["success"])
    if mode == DatasetExportMode.EXPORT_SUCCEEDED_FAILED_IN_SEPARATE_FILES:
        with h5py.File(tmp_path / "dataset_failed.hdf5") as file:
            assert set(file["data"]) == {"demo_10"}
            assert file["data/demo_10/actions"][()].tobytes() == values[1:2].numpy().tobytes()
            assert not bool(file["data/demo_10"].attrs["success"])


def test_minimum_episode_steps_survives_partial_reset_and_export(tmp_path):
    """Explicit export and close omit short rows without discarding another row's history."""
    cfg = DummyRecorderManagerCfg(dataset_export_dir_path=str(tmp_path), min_episode_steps=2, export_in_close=True)
    manager = RecorderManager(cfg, create_dummy_env(num_envs=3))
    try:
        manager.record_post_reset(None)
        manager.record_pre_step()
        manager.record_post_step()
        manager.reset([1])
        manager.record_post_reset([1])
        manager.record_pre_step()
        manager.record_post_step()

        manager.export_episodes([2, 1], [20, 10])
        assert manager.exported_failed_episode_count == 1
        manager.record_pre_step()
        manager.record_post_step()
    finally:
        manager.close()

    assert manager.exported_failed_episode_count == 2
    with h5py.File(tmp_path / "dataset.hdf5") as dataset:
        # Automatic IDs start at the episode count, so the explicit demo_20 makes the next one demo_1.
        assert set(dataset["data"]) == {"demo_20", "demo_1"}
        assert dataset["data/demo_20/record_pre_step"].shape == (2, 4)
        assert dataset["data/demo_1/record_pre_step"].shape == (3, 4)


def test_recorder_storage_boundary():
    """Keep storage independent of consumers, with batched ownership and no Python world loops."""
    import isaaclab.managers.recorder_manager as module

    source = ast.parse(inspect.getsource(module))
    # Batched buffers own collection; snapshots and capture terms have no second writer lifecycle.
    assert not {"add", "pre_export"} & vars(EpisodeData).keys()
    assert "__init__" not in vars(module.RecorderTerm)
    assert not hasattr(module.RecorderTerm, "close")
    # Observation evaluation belongs to explicit terms, never generic capture dispatch.
    assert not hasattr(module.RecorderTerm, "requires_post_step_observations")
    assert not hasattr(module.RecorderManager, "requires_post_step_observations")
    assert not any(
        isinstance(node, ast.Attribute) and node.attr in {"observation_manager", "_episodes"}
        for node in ast.walk(source)
    )
    allowed = sys.stdlib_module_names | {"isaaclab", "torch", "warp", "prettytable"}
    for node in ast.walk(source):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] in allowed for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert (node.module or "").split(".")[0] in allowed
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("exported_"):
            assert not any(isinstance(child, ast.Name) and child.id == "hasattr" for child in ast.walk(node))
    field = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == "_RecorderField")
    append = next(node for node in field.body if isinstance(node, ast.FunctionDef) and node.name == "append")
    assert not any(isinstance(node, (ast.For, ast.While, ast.comprehension)) for node in ast.walk(append))
