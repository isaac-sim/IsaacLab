# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test cases for PinkKinematicsConfiguration class."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from isaaclab.controllers.pink_ik.pink_kinematics_configuration import PinkKinematicsConfiguration
from isaaclab.utils import clone

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("load_fails", [False, True])
def test_concurrent_controller_conversion_preserves_model(monkeypatch, tmp_path, load_fails):
    """Another controller must not overwrite an export before its consumer finishes loading it."""
    from isaaclab.assets import ArticulationCfg
    from isaaclab.controllers.pink_ik import PinkIKControllerCfg, pink_ik

    urdf = (Path(__file__).parent / "urdfs/test_urdf_two_link_robot.urdf").read_text()
    first_loading, second_started, second_converted = Event(), Event(), Event()

    def convert(usd_path, output_path, force_conversion):
        output = Path(output_path) / "robot.urdf"
        name = Path(usd_path).parent.name
        output.write_text(urdf.replace("test_two_link_robot", name))
        if name == "second":
            second_converted.set()
        return str(output), ""

    def load(**kwargs):
        if not first_loading.is_set():
            first_loading.set()
            assert second_started.wait(5)
            # Give the contender a chance to overwrite the URDF while this reader is paused.
            second_converted.wait(1)
            if load_fails:
                raise RuntimeError("model loading failed")
        return PinkKinematicsConfiguration(**kwargs)

    def initialize(name):
        cfg = PinkIKControllerCfg(
            usd_path=f"/{name}/robot.usd",
            urdf_output_dir=str(tmp_path),
            joint_names=["joint_1", "joint_2"],
            all_joint_names=["joint_1", "joint_2"],
        )
        if name == "second":
            second_started.set()
        return pink_ik.PinkIKController(cfg, ArticulationCfg(), "cpu", [0, 1])

    monkeypatch.setattr(pink_ik.controller_utils, "convert_usd_to_urdf", convert)
    monkeypatch.setattr(pink_ik, "PinkKinematicsConfiguration", load)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(initialize, "first")
        assert first_loading.wait(5)
        second = pool.submit(initialize, "second")
        if load_fails:
            with pytest.raises(RuntimeError, match="model loading failed"):
                first.result(timeout=10)
        else:
            assert first.result(timeout=10).pink_configuration.full_model.name == "first"
        assert second.result(timeout=10).pink_configuration.full_model.name == "second"


class TestPinkKinematicsConfiguration:
    """Test suite for PinkKinematicsConfiguration class."""

    @pytest.fixture
    def urdf_path(self):
        """Path to test URDF file."""
        return Path(__file__).parent / "urdfs/test_urdf_two_link_robot.urdf"

    @pytest.fixture
    def mesh_path(self):
        """Path to mesh directory (empty for simple test)."""
        return ""

    @pytest.mark.parametrize("controlled_joint_names", [[], ["nonexistent_joint"]])
    def test_no_controlled_joints(self, urdf_path, mesh_path, controlled_joint_names):
        """Empty or unknown controlled joint names lock every joint."""
        pink_config = PinkKinematicsConfiguration(
            urdf_path=str(urdf_path),
            mesh_path=mesh_path,
            controlled_joint_names=controlled_joint_names,
        )

        # Check that controlled model has 0 joints
        assert pink_config.controlled_model.nq == 0
        assert len(pink_config.controlled_q) == 0

    @pytest.mark.parametrize("controlled, locked", [("joint_1", "joint_2"), ("joint_2", "joint_1")])
    def test_undercontrolled_kinematics_model(self, urdf_path, mesh_path, controlled, locked):
        """The reduced model keeps only the controlled joint and maps full configurations onto it."""

        test_model = PinkKinematicsConfiguration(
            urdf_path=str(urdf_path),
            mesh_path=mesh_path,
            controlled_joint_names=[controlled],
            copy_data=True,
            forward_kinematics=True,
        )
        # Check that the controlled model only includes the revolute joints
        assert controlled in test_model.controlled_joint_names_pinocchio_order
        assert locked not in test_model.controlled_joint_names_pinocchio_order
        assert len(test_model.controlled_joint_names_pinocchio_order) == 1  # Only the two revolute joints

        # Check that the full configuration has more elements than controlled
        assert len(test_model.full_q) > len(test_model.controlled_q)
        assert len(test_model.full_q) == len(test_model.all_joint_names_pinocchio_order)
        assert len(test_model.controlled_q) == len(test_model.controlled_joint_names_pinocchio_order)

        # A full configuration update forwards the controlled joint's own value to the reduced model
        all_names = test_model.all_joint_names_pinocchio_order
        full_q = 0.1 * np.arange(1, len(all_names) + 1)
        test_model.update(full_q)
        np.testing.assert_allclose(test_model.q, full_q[[all_names.index(controlled)]])

        # Frame Jacobians are reduced to the controlled joint's column; link_2 moves with either joint.
        jacobian = test_model.get_frame_jacobian("link_2")
        assert jacobian.shape == (6, 1)
        assert not np.allclose(jacobian, 0.0)


# The robot config only supplies ``disable_gravity``, which each row overrides, so one robot covers the branches.
@pytest.mark.parametrize(
    "fixed_base, disable_gravity, robot_name",
    [(False, False, "GR1T2_HIGH_PD_CFG"), (True, False, "GR1T2_HIGH_PD_CFG"), (False, True, "GR1T2_HIGH_PD_CFG")],
)
def test_action_gravity_compensation_with_migrated_robot_configs(fixed_base, disable_gravity, robot_name):
    """The Pink robot configs retain direct gravity access and the action's effort targets."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch

    from isaaclab.envs.mdp.actions.pink_task_space_actions import PinkInverseKinematicsAction

    import isaaclab_assets

    robot_cfg = clone(getattr(isaaclab_assets, robot_name))
    robot_cfg.spawn.rigid_props.disable_gravity = disable_gravity
    num_base_dofs = 0 if fixed_base else 6
    forces = torch.arange(1, 2 * (3 + num_base_dofs) + 1, dtype=torch.float32).reshape(2, -1)
    asset = SimpleNamespace(
        cfg=robot_cfg,
        data=SimpleNamespace(gravity_compensation_forces=SimpleNamespace(torch=forces)),
        num_base_dofs=num_base_dofs,
        set_joint_effort_target_index=Mock(),
    )
    action = SimpleNamespace(
        _asset=asset, _controlled_joint_ids=[0, 2], _controlled_joint_ids_tensor=torch.tensor([0, 2])
    )
    PinkInverseKinematicsAction._apply_gravity_compensation(action)

    if disable_gravity:
        asset.set_joint_effort_target_index.assert_not_called()
    else:
        asset.set_joint_effort_target_index.assert_called_once()
        kwargs = asset.set_joint_effort_target_index.call_args.kwargs
        assert kwargs["joint_ids"] == [0, 2]
        expected = forces[:, [0, 2]] if fixed_base else forces[:, [6, 8]]
        torch.testing.assert_close(kwargs["target"], expected)
