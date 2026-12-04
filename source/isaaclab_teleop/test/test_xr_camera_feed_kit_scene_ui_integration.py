# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Launch real Scene UI extensions without starting an XR runtime."""

_SCENE_UI_KIT_ARGS = " ".join(
    (
        "--enable omni.kit.xr.core",
        "--enable omni.kit.scene_view.xr",
        "--enable omni.kit.scene_view.xr_utils",
        "--/rtx/scenePartitioning/showAllPartitionsByDefault=false",
    )
)

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(enable_cameras=True, device="cpu", kit_args=_SCENE_UI_KIT_ARGS)

import omni.kit.app

simulation_app = omni.kit.app.get_app()

import pytest
from isaaclab_teleop.camera_feed import _PanelDescriptor
from isaaclab_teleop.camera_feed_kit_scene_ui import _KitSceneUiCameraFeedPresenter

import isaaclab.sim as sim_utils

pytestmark = [pytest.mark.integration, pytest.mark.isaacsim_ci]


@pytest.mark.parametrize("use_scene_partition", [False, True])
def test_real_scene_ui_imports_and_constructs_world_panel(use_scene_partition):
    """The real Scene UI extensions provide the signatures used by PiP."""
    sim_utils.create_new_stage()
    stage = sim_utils.get_current_stage()
    camera = stage.DefinePrim("/_xr/stage/xrCamera", "Camera")
    root_before = stage.GetRootLayer().ExportToString()
    presenter = _KitSceneUiCameraFeedPresenter()
    descriptor = _PanelDescriptor(
        label="Camera",
        width_m=0.48,
        offset_m=(0.0, 0.0),
        distance_m=0.8,
        placement="world",
        world_position_m=(0.0, 0.8, 1.6),
        world_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
        use_scene_partition=use_scene_partition,
    )

    panel = None
    try:
        panel = presenter.create_panel(descriptor, width=720, height=450)
        assert panel._container is not None
        assert panel._component is not None
        if use_scene_partition:
            assert panel._partition_ready
            assert camera.GetAttribute("omni:scenePartition").Get() == "isaaclab_teleop_xr_camera_pip"
            assert stage.GetPrimAtPath("/ui").GetAttribute("primvars:omni:scenePartition").Get() == (
                "isaaclab_teleop_xr_camera_pip"
            )
    finally:
        if panel is not None:
            panel.close()

    assert panel._closed
    assert not camera.GetAttribute("omni:scenePartition").IsValid()
    assert stage.GetRootLayer().ExportToString() == root_before
