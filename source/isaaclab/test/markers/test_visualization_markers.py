# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from isaaclab.test.utils import launch_test_simulation
from isaaclab.utils import clone

launch_test_simulation()


import isaaclab_visualizers.newton.newton_visualization_markers as newton_markers
import pytest
import torch

import isaaclab.sim as sim_utils
from isaaclab.cloner import make_clone_plan
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG, POSITION_GOAL_MARKER_CFG
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils.math import random_orientation

pytestmark = pytest.mark.integration


@pytest.fixture
def sim():
    """Create a blank new stage for each test."""
    # Simulation time-step
    dt = 0.01
    # Open a new stage
    sim_utils.create_new_stage()
    # Load kit helper
    sim_context = SimulationContext(SimulationCfg(dt=dt))
    yield sim_context
    # Cleanup
    sim_context._disable_app_control_on_stop_handle = True  # prevent timeout
    sim_context.stop()
    sim_context.clear_instance()
    sim_utils.close_stage()


class _FakeMarkerVisualizer:
    def __init__(self, *, enable_markers: bool = True, pumps_app_update: bool = False):
        self.cfg = type("Cfg", (), {"enable_markers": enable_markers})()
        self._pumps_app_update = pumps_app_update

    def supports_markers(self):
        return True

    def pumps_app_update(self):
        return self._pumps_app_update

    def stop(self):
        pass

    def close(self):
        pass


def test_rendering_context_authors_visible_usd_point_instancer(sim):
    """Rendering-active contexts should create visible USD marker prims."""
    from pxr import UsdGeom

    sim._has_offscreen_render = True
    config = VisualizationMarkersCfg(
        prim_path="/World/Visuals/rendered_marker",
        markers={
            "failure": sim_utils.CuboidCfg(
                size=(0.1, 0.1, 0.1),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.15, 0.15)),
                visible=True,
            ),
            "success": sim_utils.CuboidCfg(
                size=(0.1, 0.1, 0.1),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.15, 0.25, 0.15)),
                visible=True,
            ),
        },
    )
    test_marker = VisualizationMarkers(config)
    assert test_marker.num_prototypes == 2
    test_marker.visualize(
        translations=torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], device=sim.device),
        marker_indices=torch.tensor([0, 1], device=sim.device),
    )

    stage = sim_utils.get_current_stage()
    instancer_prim = stage.GetPrimAtPath(test_marker.prim_path)
    instancer = UsdGeom.PointInstancer(instancer_prim)

    assert instancer_prim.IsValid()
    assert instancer
    assert UsdGeom.Imageable(instancer_prim).GetVisibilityAttr().Get() != UsdGeom.Tokens.invisible
    assert len(instancer.GetPositionsAttr().Get()) == 2
    assert list(instancer.GetProtoIndicesAttr().Get()) == [0, 1]


def test_environment_ids_author_scene_partitions_and_rebuild_only_on_change(sim, monkeypatch):
    """Per-instance environment IDs author vertex-interpolated scene-partition tokens, rebuilt only on change.

    Marker ownership is static in most tasks, but ``visualize`` runs every frame. Rebuilding the
    token array anyway costs a device synchronization and one string per marker per frame.
    """
    from pxr import Sdf, UsdGeom, Vt

    sim._has_offscreen_render = True
    stage = sim_utils.get_current_stage()
    config = VisualizationMarkersCfg(
        prim_path="/World/Visuals/cached_partition_marker",
        markers={"test": sim_utils.SphereCfg(radius=0.1)},
    )
    test_marker = VisualizationMarkers(config)
    translations = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], device=sim.device)
    environment_ids = torch.tensor([1, 0], device=sim.device)
    test_marker.visualize(translations=translations, environment_ids=environment_ids)
    primvar = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(test_marker.prim_path)).GetPrimvar("omni:scenePartition")
    assert not primvar or not primvar.GetAttr().HasAuthoredValueOpinion()
    plan = make_clone_plan((), ((),), 2, env_template="/Lab/Cells/Cell{}")
    sim.set_clone_plan(plan)
    for env_id in range(2):
        env_prim = stage.DefinePrim(plan.env_template.format(env_id), "Xform")
        env_prim.CreateAttribute("primvars:omni:scenePartition", Sdf.ValueTypeNames.Token).Set(f"env_{env_id}")
    test_marker.visualize(translations=translations, environment_ids=environment_ids)

    primvar = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(test_marker.prim_path)).GetPrimvar("omni:scenePartition")
    assert primvar
    assert primvar.GetTypeName() == Sdf.ValueTypeNames.TokenArray
    assert primvar.GetInterpolation() == UsdGeom.Tokens.vertex
    assert list(primvar.Get()) == ["env_1", "env_0"]

    rebuilt_token_arrays = []
    original_token_array = Vt.TokenArray

    def _counting_token_array(*args, **kwargs):
        rebuilt_token_arrays.append(args)
        return original_token_array(*args, **kwargs)

    monkeypatch.setattr(Vt, "TokenArray", _counting_token_array)
    # Markers move every frame while their environment ownership stays fixed.
    test_marker.visualize(translations=translations + 0.1, environment_ids=environment_ids)

    assert rebuilt_token_arrays == []
    assert list(primvar.Get()) == ["env_1", "env_0"]

    # New environment IDs still re-author the partition tokens.
    test_marker.visualize(translations=translations, environment_ids=torch.tensor([0, 1], device=sim.device))
    assert list(primvar.Get()) == ["env_0", "env_1"]


def test_environment_ids_require_active_scene_partitions(sim):
    """Environment IDs should not partition markers when renderer stage preparation is inactive."""
    from pxr import UsdGeom

    sim._has_offscreen_render = True
    config = VisualizationMarkersCfg(
        prim_path="/World/Visuals/unpartitioned_marker",
        markers={"test": sim_utils.SphereCfg(radius=0.1)},
    )
    test_marker = VisualizationMarkers(config)
    test_marker.visualize(
        translations=torch.tensor([[0.0, 0.0, 0.0]], device=sim.device),
        environment_ids=torch.tensor([0], device=sim.device),
    )

    instancer_prim = sim_utils.get_current_stage().GetPrimAtPath(test_marker.prim_path)
    primvar = UsdGeom.PrimvarsAPI(instancer_prim).GetPrimvar("omni:scenePartition")
    assert not primvar or not primvar.GetAttr().HasAuthoredValueOpinion()


def test_environment_ids_must_match_marker_count(sim):
    """Each marker instance should require one environment ID."""
    sim._has_offscreen_render = True
    config = VisualizationMarkersCfg(
        prim_path="/World/Visuals/mismatched_partition_marker",
        markers={"test": sim_utils.SphereCfg(radius=0.1)},
    )
    test_marker = VisualizationMarkers(config)

    with pytest.raises(ValueError, match="one index per marker"):
        test_marker.visualize(
            translations=torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], device=sim.device),
            environment_ids=torch.tensor([0], device=sim.device),
        )


def test_first_visualize_defaults_to_first_prototype_when_count_matches_prototypes(sim):
    """Omitted marker indices should not preserve initialization prototype placeholders."""
    from pxr import UsdGeom

    sim._has_offscreen_render = True
    config = VisualizationMarkersCfg(
        prim_path="/World/Visuals/default_marker_indices",
        markers={
            "frame": sim_utils.SphereCfg(radius=0.1),
            "line": sim_utils.CuboidCfg(size=(0.1, 0.1, 0.1)),
        },
    )
    test_marker = VisualizationMarkers(config)

    test_marker.visualize(translations=torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]], device=sim.device))

    instancer = UsdGeom.PointInstancer(sim_utils.get_current_stage().GetPrimAtPath(test_marker.prim_path))
    assert list(instancer.GetProtoIndicesAttr().Get()) == [0, 0]


def test_usd_marker(sim):
    """Test with marker from a USD."""
    from pxr import UsdGeom

    sim._has_offscreen_render = True
    # create a marker
    config = clone(FRAME_MARKER_CFG)
    config.prim_path = "/World/Visuals/test_frames"
    test_marker = VisualizationMarkers(config)

    # play the simulation
    sim.reset()
    # grow and then shrink the number of frames
    for num_frames in (50, 20):
        frame_translations = torch.randn(num_frames, 3, device=sim.device)
        frame_rotations = random_orientation(num_frames, device=sim.device)
        test_marker.visualize(translations=frame_translations, orientations=frame_rotations)
        assert test_marker.count == num_frames
    # update the kit
    sim.step()
    assert test_marker.count == num_frames
    # The shrunk point instancer authors exactly the remaining frames.
    instancer = UsdGeom.PointInstancer(sim_utils.get_current_stage().GetPrimAtPath(test_marker.prim_path))
    assert len(instancer.GetPositionsAttr().Get()) == num_frames
    assert len(instancer.GetProtoIndicesAttr().Get()) == num_frames


def test_visualization_skips_updates_when_invisible(sim):
    """When invisible, visualize should not update marker state."""
    # create a marker
    config = clone(POSITION_GOAL_MARKER_CFG)
    config.prim_path = "/World/Visuals/test_protos"
    test_marker = VisualizationMarkers(config)
    initial_count = test_marker.count
    # Unused inputs are ignored until a backend becomes active.
    test_marker.visualize(
        translations=torch.zeros(3, 3, device=sim.device), orientations=torch.zeros(2, 4, device=sim.device)
    )
    assert test_marker.count == initial_count
    sim._has_offscreen_render = True
    test_marker.visualize(translations=torch.zeros(3, 3, device=sim.device))
    assert test_marker.count == 3

    # play the simulation
    sim.reset()

    # check that visibility is true
    assert test_marker.is_visible()
    frame_translations = torch.randn(4, 3, device=sim.device)
    marker_indices = torch.zeros(4, dtype=torch.int32, device=sim.device)
    test_marker.visualize(translations=frame_translations, marker_indices=marker_indices)
    assert test_marker.count == 4

    # update the kit
    sim.step()
    # make invisible
    test_marker.set_visibility(False)

    # check that visibility is false
    assert not test_marker.is_visible()
    test_marker.visualize(
        translations=torch.randn(8, 3, device=sim.device),
        marker_indices=torch.zeros(8, dtype=torch.int32, device=sim.device),
    )

    assert test_marker.count == 4


def test_newton_marker_backend_registers_and_updates_state_without_frame_capture(sim):
    """Newton marker backend state should be registered and ready for Newton-family viewers."""
    sim._visualizers.append(_FakeMarkerVisualizer(pumps_app_update=False))
    config = clone(POSITION_GOAL_MARKER_CFG)
    config.prim_path = "/World/Visuals/newton_marker_state"
    test_marker = VisualizationMarkers(config)
    translations = torch.arange(6, dtype=torch.float32, device=sim.device).reshape(2, 3)
    marker_indices = torch.tensor([0, 0], device=sim.device)

    # Host inputs must use the configured simulation device, even on the first update.
    test_marker.visualize(translations=translations.cpu().numpy(), marker_indices=[0, 0])

    newton_backend = test_marker._backends[0]
    assert isinstance(newton_backend, newton_markers.NewtonVisualizationMarkers)
    assert sim.vis_marker_registry.get_groups()[newton_backend.group_id] is newton_backend
    assert torch.equal(newton_backend.translations, translations)
    assert torch.equal(newton_backend.marker_indices, marker_indices.to(dtype=torch.int32))
    assert newton_backend.count == 2
    assert newton_backend.translations.device == translations.device
    test_marker.visualize(scales=torch.ones((2, 3)), marker_indices=[0, 0])
    assert newton_backend.scales.device == newton_backend.marker_indices.device == translations.device
    torch.testing.assert_close(newton_backend.translations, translations)
