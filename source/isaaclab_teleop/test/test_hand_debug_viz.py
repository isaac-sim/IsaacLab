# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# pyright: reportPrivateUsage=none

"""Tests for hand joint debug visualization plumbing.

Covers :meth:`TeleopSessionLifecycle._chain_hand_presence_outputs` (HandsSource
auto-discovery),
:func:`~isaaclab_teleop.visualizers.hand_joint_visualizer._extract_world_joint_positions`,
and :func:`~isaaclab_teleop.visualizers.controller_aim_visualizer._aim_world_pose`
(anchor-to-world transform math, including regressions for markers staying
world-frame correct under a ``target_T_world`` rebase).

All heavy dependencies (isaacteleop, carb, omni.kit, isaacsim) are stubbed in a
:class:`ModuleSandbox` so these tests run in a plain Python environment.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import torch
from teleop_stubs import TELEOP_AND_KIT_MODULES, ModuleSandbox


class _FakeHandsSource:
    """Stand-in for ``isaacteleop...HandsSource`` (class attrs + output())."""

    LEFT = "hand_left"
    RIGHT = "hand_right"

    def __init__(self, name: str) -> None:
        self.name = name

    def output(self, key: str) -> str:
        return f"selector:{self.name}:{key}"


class _FakeOutputCombiner:
    """Captures the output mapping passed to ``OutputCombiner``."""

    def __init__(self, output_mapping: dict) -> None:
        self.output_mapping = output_mapping


class _FakeHandInputIndex:
    """Stand-in for the generated ``HandInputIndex`` enum."""

    JOINT_POSITIONS = 0


class _FakeControllerInputIndex:
    """Stand-in for the generated ``ControllerInputIndex`` enum (real index values)."""

    AIM_POSITION = 3
    AIM_ORIENTATION = 4
    AIM_IS_VALID = 5


class _FakeControllersSource:
    """Stand-in for ``isaacteleop...ControllersSource`` (class attrs + output())."""

    LEFT = "controller_left"
    RIGHT = "controller_right"

    def __init__(self, name: str) -> None:
        self.name = name

    def output(self, key: str) -> str:
        return f"selector:{self.name}:{key}"


class _FakeBaseRetargeter:
    """Stand-in base class so modules subclassing ``BaseRetargeter`` import cleanly."""

    def __init__(self, name: str) -> None:
        self.name = name


# The lifecycle and visualizers import Isaac Teleop and Kit; the sandbox stubs them for this module only.
_sandbox = ModuleSandbox(TELEOP_AND_KIT_MODULES)
_sandbox.stubs["isaacteleop.retargeting_engine.deviceio_source_nodes"].HandsSource = _FakeHandsSource
_sandbox.stubs["isaacteleop.retargeting_engine.deviceio_source_nodes"].ControllersSource = _FakeControllersSource
_sandbox.stubs["isaacteleop.retargeting_engine.interface"].OutputCombiner = _FakeOutputCombiner
_sandbox.stubs["isaacteleop.retargeting_engine.interface"].BaseRetargeter = _FakeBaseRetargeter
_sandbox.stubs["isaacteleop.retargeting_engine.interface"].RetargeterIOType = dict
_sandbox.stubs["isaacteleop.retargeting_engine.tensor_types"].HandInputIndex = _FakeHandInputIndex
_sandbox.stubs["isaacteleop.retargeting_engine.tensor_types"].ControllerInputIndex = _FakeControllerInputIndex
with _sandbox.active():
    from isaaclab_teleop.isaac_teleop_cfg import IsaacTeleopCfg
    from isaaclab_teleop.session_lifecycle import TeleopSessionLifecycle
    from isaaclab_teleop.visualizers.controller_aim_visualizer import _aim_world_pose
    from isaaclab_teleop.visualizers.hand_joint_visualizer import _extract_world_joint_positions

_module_sandbox = _sandbox.autouse_fixture()


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _FakeLeaf:
    """A generic non-HandsSource leaf node."""

    def __init__(self, name: str) -> None:
        self.name = name


class _FakePipeline:
    """Stand-in for a user pipeline (leaf nodes + action output)."""

    def __init__(self, leaves: list, outputs: tuple[str, ...] = ()) -> None:
        self._leaves = leaves
        self._outputs = outputs

    def get_leaf_nodes(self) -> list:
        return self._leaves

    def output(self, key: str) -> str:
        return f"selector:user_pipeline:{key}"

    def output_types(self) -> dict:
        return dict.fromkeys(("action", *self._outputs), object())


class _FakeTensorGroup:
    """Stand-in for an ``OptionalTensorGroup`` carrying joint positions."""

    def __init__(self, positions, is_none: bool = False) -> None:
        self._positions = positions
        self.is_none = is_none

    def __getitem__(self, idx):
        assert idx == _FakeHandInputIndex.JOINT_POSITIONS
        return self._positions


# ===========================================================================
# _chain_hand_presence_outputs: HandsSource auto-discovery
# ===========================================================================


class TestChainHandDebugOutputs:
    def test_mapping_untouched_without_hands_source(self):
        pipeline = _FakePipeline([_FakeLeaf("controllers"), _FakeLeaf("head")])
        mapping: dict = {"action": "selector:user_pipeline:action"}
        TeleopSessionLifecycle._chain_hand_presence_outputs(pipeline, mapping)
        assert mapping == {"action": "selector:user_pipeline:action"}

    def test_explicit_filtered_hand_outputs_take_precedence_over_raw_source(self):
        pipeline = _FakePipeline(
            [_FakeHandsSource("hands")],
            outputs=(TeleopSessionLifecycle.HAND_LEFT_KEY, TeleopSessionLifecycle.HAND_RIGHT_KEY),
        )
        mapping: dict = {}
        TeleopSessionLifecycle._chain_hand_presence_outputs(pipeline, mapping)
        assert mapping == {
            TeleopSessionLifecycle.HAND_LEFT_KEY: "selector:user_pipeline:hand_left",
            TeleopSessionLifecycle.HAND_RIGHT_KEY: "selector:user_pipeline:hand_right",
        }


# ===========================================================================
# start(): chaining gated by the enable_debug_visualization lifecycle arg
# ===========================================================================


class TestStartChaining:
    def _start(self, enable_debug_visualization: bool) -> TeleopSessionLifecycle:
        # The HandsSource is discovered even when it is not the first leaf.
        pipeline = _FakePipeline([_FakeLeaf("controllers"), _FakeHandsSource("hands")])
        cfg = IsaacTeleopCfg(pipeline_builder=lambda: pipeline, control_channel_uuid=None)
        lifecycle = TeleopSessionLifecycle(cfg, enable_debug_visualization=enable_debug_visualization)
        with patch.object(lifecycle, "_try_start_session", return_value=True):
            lifecycle.start()
        return lifecycle

    def test_start_chains_when_enabled(self):
        lifecycle = self._start(enable_debug_visualization=True)
        assert lifecycle.pipeline.output_mapping[TeleopSessionLifecycle.HAND_LEFT_KEY] == "selector:hands:hand_left"
        assert lifecycle.pipeline.output_mapping[TeleopSessionLifecycle.HAND_RIGHT_KEY] == "selector:hands:hand_right"
        assert TeleopSessionLifecycle._CONTROLLER_LEFT_KEY in lifecycle.pipeline.output_mapping

    def test_start_chains_hand_presence_but_not_left_controller_when_disabled(self):
        lifecycle = self._start(enable_debug_visualization=False)
        assert TeleopSessionLifecycle.HAND_LEFT_KEY in lifecycle.pipeline.output_mapping
        assert TeleopSessionLifecycle.HAND_RIGHT_KEY in lifecycle.pipeline.output_mapping
        assert TeleopSessionLifecycle._CONTROLLER_LEFT_KEY not in lifecycle.pipeline.output_mapping
        # The right controller is always chained for button polling.
        assert TeleopSessionLifecycle._CONTROLLER_RIGHT_KEY in lifecycle.pipeline.output_mapping


# ===========================================================================
# _extract_world_joint_positions: anchor-to-world transform math
# ===========================================================================


class TestExtractWorldJointPositions:
    @pytest.mark.parametrize("hands_present", [False, True], ids=["no_hand_data", "hands_inactive"])
    def test_none_when_hands_inactive(self, hands_present):
        result = {}
        if hands_present:
            result = {
                TeleopSessionLifecycle.HAND_LEFT_KEY: _FakeTensorGroup(None, is_none=True),
                TeleopSessionLifecycle.HAND_RIGHT_KEY: _FakeTensorGroup(None, is_none=True),
            }
        assert _extract_world_joint_positions(result, np.eye(4)) is None

    def test_both_hands_are_concatenated(self):
        left = np.zeros((26, 3), dtype=np.float32)
        right = np.ones((26, 3), dtype=np.float32)
        result = {
            TeleopSessionLifecycle.HAND_LEFT_KEY: _FakeTensorGroup(left),
            TeleopSessionLifecycle.HAND_RIGHT_KEY: _FakeTensorGroup(right),
        }
        positions = _extract_world_joint_positions(result, np.eye(4))
        assert positions.shape == (52, 3)
        torch.testing.assert_close(positions[:26], torch.zeros(26, 3))
        torch.testing.assert_close(positions[26:], torch.ones(26, 3))

    @pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy], ids=["numpy", "torch"])
    def test_world_transform_applied(self, to_input):
        """Regression: markers must be placed via world_T_anchor, not the
        (possibly rebased) pipeline transform.

        90 deg rotation about +z plus translation: anchor-frame (1, 0, 0)
        must land at world (t_x + 0, t_y + 1, t_z + 0).
        """
        world_T_anchor = np.array(
            [
                [0.0, -1.0, 0.0, 10.0],
                [1.0, 0.0, 0.0, 20.0],
                [0.0, 0.0, 1.0, 30.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        joints = to_input(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        result = {TeleopSessionLifecycle.HAND_RIGHT_KEY: _FakeTensorGroup(joints)}
        positions = _extract_world_joint_positions(result, world_T_anchor)
        torch.testing.assert_close(positions, torch.tensor([[10.0, 21.0, 30.0]]))


# ===========================================================================
# _aim_world_pose: controller aim transform math
# ===========================================================================


class _FakeControllerGroup:
    """Stand-in for a controller ``OptionalTensorGroup``."""

    def __init__(self, position, quat_xyzw, aim_valid: bool = True, is_none: bool = False) -> None:
        self._fields = {
            _FakeControllerInputIndex.AIM_POSITION: position,
            _FakeControllerInputIndex.AIM_ORIENTATION: quat_xyzw,
            _FakeControllerInputIndex.AIM_IS_VALID: aim_valid,
        }
        self.is_none = is_none

    def __getitem__(self, idx):
        return self._fields[idx]


_IDENTITY_XYZW = [0.0, 0.0, 0.0, 1.0]


class TestAimWorldPose:
    @pytest.mark.parametrize(
        "group",
        [
            None,
            _FakeControllerGroup([0, 0, 0], _IDENTITY_XYZW, is_none=True),
            _FakeControllerGroup([0, 0, 0], _IDENTITY_XYZW, aim_valid=False),
        ],
        ids=["missing", "inactive", "invalid_aim"],
    )
    def test_invalid_aim(self, group):
        assert _aim_world_pose(group, np.eye(4)) is None

    def test_identity_transform_passes_through_xyzw(self):
        """Aim orientations stay XYZW end-to-end: OpenXR and
        :meth:`VisualizationMarkers.visualize` share the convention, so an
        identity anchor transform must not reorder components."""
        # 90 deg about +x: xyzw = (sin45, 0, 0, cos45)
        s = np.sin(np.pi / 4)
        c = np.cos(np.pi / 4)
        group = _FakeControllerGroup([1.0, 2.0, 3.0], [s, 0.0, 0.0, c])
        position, quat_xyzw = _aim_world_pose(group, np.eye(4))
        np.testing.assert_allclose(position, [1.0, 2.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(quat_xyzw, [s, 0.0, 0.0, c], atol=1e-6)

    def test_world_transform_applied(self):
        """Regression: aim axes must be placed via world_T_anchor.

        90 deg rotation about +z plus translation: anchor-frame position
        (1, 0, 0) with identity orientation must land at world
        (t_x, t_y + 1, t_z) oriented 90 deg about +z.
        """
        world_T_anchor = np.array(
            [
                [0.0, -1.0, 0.0, 10.0],
                [1.0, 0.0, 0.0, 20.0],
                [0.0, 0.0, 1.0, 30.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        group = _FakeControllerGroup([1.0, 0.0, 0.0], _IDENTITY_XYZW)
        position, quat_xyzw = _aim_world_pose(group, world_T_anchor)
        np.testing.assert_allclose(position, [10.0, 21.0, 30.0], atol=1e-6)
        s = np.sin(np.pi / 4)
        c = np.cos(np.pi / 4)
        np.testing.assert_allclose(quat_xyzw, [0.0, 0.0, s, c], atol=1e-6)
