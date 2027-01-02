# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the single-stage Franka Pour task configuration."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp

from isaaclab.utils import update_from_dict, validate
from isaaclab.utils.assets import ISAACLAB_CONSOLIDATED_ASSET_DIR

from isaaclab_tasks.contrib.franka_pour import pour_env
from isaaclab_tasks.contrib.franka_pour.geometry import SOURCE_CUP_GEOMETRY
from isaaclab_tasks.contrib.franka_pour.mdp.actions import CurriculumGripperPositionAction
from isaaclab_tasks.contrib.franka_pour.mdp.actions_cfg import CurriculumGripperPositionActionCfg
from isaaclab_tasks.contrib.franka_pour.media import media_particle_count
from isaaclab_tasks.contrib.franka_pour.pour_env_cfg import (
    _MEDIA_FILL_RESOLUTION,
    FrankaPourResetDatasetEnvCfg,
    _reset_dataset_task_contract,
    _resolve_pour_solver_tree,
    configure_mpm_capacities,
)


def test_reset_dataset_path_is_repo_relative_and_missing_error_is_actionable(monkeypatch, tmp_path):
    """Relative artifacts share the generator's root and missing files name the recovery command."""
    repo_root = tmp_path / "repo"
    dataset_path = repo_root / "datasets/franka_pour/reset_dataset.pt"
    dataset_path.parent.mkdir(parents=True)
    dataset_path.touch()
    monkeypatch.setattr(pour_env, "_REPO_ROOT", repo_root)
    monkeypatch.chdir(tmp_path)

    assert pour_env._resolve_reset_dataset_path("datasets/franka_pour/reset_dataset.pt") == dataset_path.resolve()

    dataset_path.unlink()
    with pytest.raises(FileNotFoundError) as exc_info:
        pour_env._resolve_reset_dataset_path("datasets/franka_pour/reset_dataset.pt")
    message = str(exc_info.value)
    assert str(dataset_path.resolve()) in message
    assert "uv run python scripts/tools/generate_franka_pour_reset_dataset.py --device cuda:0" in message


def test_source_fill_level_controls_height_and_particle_count():
    """The fill setting raises the free surface and is resolved after command-line overrides."""
    cfg = FrankaPourResetDatasetEnvCfg()
    media = cfg.scene.media
    reset_contract = _reset_dataset_task_contract(cfg)
    voxel_size = media.spawn.voxel_size
    particles_per_cell = media.spawn.particles_per_cell
    assert cfg.source_fill_level == 0.70
    default_particle_count = media_particle_count(media)

    cfg.scene.num_envs = 1
    cfg.source_fill_level = 0.30
    configure_mpm_capacities(cfg)
    low_particle_count = media_particle_count(media)
    low_cell_capacity = _resolve_pour_solver_tree(cfg).media_solver.max_active_cell_count
    assert 0 < low_particle_count < default_particle_count
    assert low_cell_capacity >= low_particle_count

    cfg.source_fill_level = 0.50
    configure_mpm_capacities(cfg)

    assert cfg.scene.media is media
    assert low_particle_count < media_particle_count(media) < default_particle_count
    requested_waterline = SOURCE_CUP_GEOMETRY.bottom_thickness + 0.50 * SOURCE_CUP_GEOMETRY.cavity_depth
    assert float(media.spawn.upper[2]) == pytest.approx(
        requested_waterline,
        abs=0.5 * _MEDIA_FILL_RESOLUTION + 1.0e-9,
    )

    cfg.source_fill_level = 1.0
    configure_mpm_capacities(cfg)
    full_particle_count = media_particle_count(media)
    full_cell_capacity = _resolve_pour_solver_tree(cfg).media_solver.max_active_cell_count
    assert full_particle_count > default_particle_count
    assert full_cell_capacity >= full_particle_count
    assert full_cell_capacity > low_cell_capacity
    assert media.spawn.voxel_size == voxel_size
    assert media.spawn.particles_per_cell == particles_per_cell
    assert _reset_dataset_task_contract(cfg) == reset_contract


@pytest.mark.parametrize("fill_level", [0.0, 1.1, float("nan")])
def test_source_fill_level_rejects_empty_or_out_of_range_tasks(fill_level):
    """A pouring episode needs a finite, non-empty fill no higher than the cup."""
    cfg = FrankaPourResetDatasetEnvCfg()
    cfg.source_fill_level = fill_level

    with pytest.raises(ValueError, match="source_fill_level must lie in \\(0, 1\\]"):
        validate(cfg)


def test_nested_overrides_are_authoritative_without_rebuilding_assets():
    """Hydra-style updates mutate the actual scene and solver configuration objects."""
    cfg = FrankaPourResetDatasetEnvCfg()
    source_cup = cfg.scene.source_cup
    media = cfg.scene.media
    solver = _resolve_pour_solver_tree(cfg)
    reset_contract = _reset_dataset_task_contract(cfg)

    update_from_dict(
        cfg,
        {
            "scene": {"source_cup": {"init_state": {"pos": [0.6, 0.0, 0.0]}}},
            "sim": {"physics": {"num_substeps": 5, "use_cuda_graph": False}},
        },
    )
    solver.media_solver.max_iterations = 17
    validate(cfg)

    assert cfg.scene.source_cup is source_cup
    assert cfg.scene.media is media
    assert _resolve_pour_solver_tree(cfg) == solver
    assert tuple(cfg.scene.source_cup.init_state.pos) == (0.6, 0.0, 0.0)
    assert tuple(cfg.scene.media.init_state.pos) == tuple(cfg.scene.source_cup.init_state.pos)
    assert tuple(cfg.scene.media.init_state.rot) == tuple(cfg.scene.source_cup.init_state.rot)
    assert cfg.sim.physics.num_substeps == 5
    assert solver.media_solver.max_iterations == 17
    assert not cfg.sim.physics.use_cuda_graph
    assert _reset_dataset_task_contract(cfg) == reset_contract


def test_reset_dataset_contract_stores_root_relative_robot_asset_paths():
    """Reset artifacts identify both robot files independently of the configured asset root."""
    cfg = FrankaPourResetDatasetEnvCfg()

    robot_asset = _reset_dataset_task_contract(cfg)["robot_asset"]
    assert robot_asset == ("Robots/FrankaEmika/franka_panda_arm.usda", "Robots/FrankaEmika/panda_hand.usda")
    assert cfg.scene.robot.spawn.base.usd_path == f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/{robot_asset[0]}"
    assert cfg.scene.robot.spawn.parts["Gripper"].asset.usd_path == (
        f"{ISAACLAB_CONSOLIDATED_ASSET_DIR}/{robot_asset[1]}"
    )
    assert cfg.scene.robot.spawn.base.variants == {"Physics": "mujoco", "Colliders": "convex_hulls"}


def test_capacity_resolution_only_updates_world_dependent_solver_limits():
    """Late world-count resolution does not clone or reconstruct task assets."""
    cfg = FrankaPourResetDatasetEnvCfg()
    source_cup = cfg.scene.source_cup
    target_cup = cfg.scene.target_cup
    media = cfg.scene.media
    solver = _resolve_pour_solver_tree(cfg).media_solver

    cfg.scene.num_envs = 1
    configure_mpm_capacities(cfg)
    assert solver.max_active_cell_count == 512
    assert (solver.max_leaf_node_count, solver.max_lower_node_count, solver.max_upper_node_count) == (-1, -1, -1)

    cfg.scene.num_envs = 7
    configure_mpm_capacities(cfg)
    assert solver.max_active_cell_count == 3584
    assert (solver.max_leaf_node_count, solver.max_lower_node_count, solver.max_upper_node_count) == (-1, -1, -1)

    cfg.mpm_cell_cap_override = 16
    configure_mpm_capacities(cfg)
    assert solver.max_active_cell_count == 16
    assert (solver.max_leaf_node_count, solver.max_lower_node_count, solver.max_upper_node_count) == (-1, -1, -1)
    assert cfg.scene.source_cup is source_cup
    assert cfg.scene.target_cup is target_cup
    assert cfg.scene.media is media


def test_final_validation_checks_runtime_allocation_values():
    """Invalid post-construction overrides are rejected by the standard config hook."""
    cfg = FrankaPourResetDatasetEnvCfg()
    cfg.mpm_cell_capacity_alignment = 0

    with pytest.raises(ValueError, match="mpm_cell_capacity_alignment must be a positive integer"):
        validate(cfg)


@pytest.mark.parametrize(
    ("term_path", "parameter", "value", "message"),
    [
        (("observations", "media", "cup_velocity"), "surface_radius", 0.0, "surface_radius"),
        (("terminations", "source_receiver_overlap"), "clearance", -0.1, "clearance"),
        (("terminations", "lost_grasp"), "terminate", 1, "lost_grasp.terminate"),
    ],
)
def test_constant_mdp_parameters_are_validated_before_stepping(term_path, parameter, value, message):
    """Manager-term constants fail at config validation instead of inside batched MDP calls."""
    cfg = FrankaPourResetDatasetEnvCfg()
    term = cfg
    for field in term_path:
        term = getattr(term, field)
    term.params[parameter] = value

    with pytest.raises((TypeError, ValueError), match=message):
        validate(cfg)


def test_gripper_target_moves_a_fraction_of_the_way_to_each_command():
    """The filtered finger target keeps its history although the binary command is processed in place."""

    class JointIds(list):
        warp = wp.array([0, 1], dtype=wp.int32, device="cpu")
        torch = wp.to_torch(warp)

    robot = SimpleNamespace(num_joints=2, find_joints=lambda *_a, **_k: (JointIds([0, 1]), ["finger_l", "finger_r"]))
    env = SimpleNamespace(num_envs=1, device="cpu", scene={"robot": robot})
    cfg = CurriculumGripperPositionActionCfg(asset_name="robot", joint_names=["finger_.*"], alpha=0.5)
    action = CurriculumGripperPositionAction(cfg, env)

    for expected in (0.0125, 0.01875):
        action.process_actions(torch.ones(1, 1))
        torch.testing.assert_close(action.processed_actions, torch.full((1, 2), expected))
