# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVRTX adapter for the shared rigid-object rendering contract."""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from isaaclab.sim import SimulationCfg, build_simulation_context

_CONTRACT_DIR = Path(__file__).resolve().parents[2] / "isaaclab" / "test" / "renderers"
if str(_CONTRACT_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTRACT_DIR))

from rigid_object_rendering_contract import (  # noqa: E402
    RigidObjectRenderingBackend,
    run_rigid_object_scale_and_pose_rendering_contract,
)

_REQUIRED_MODULES = ("isaaclab_ov", "ovrtx", "ovphysx")
_MISSING_MODULES = [module for module in _REQUIRED_MODULES if importlib.util.find_spec(module) is None]
_OVSTAGE_AVAILABLE = importlib.util.find_spec("ovstage") is not None

pytestmark = [
    pytest.mark.integration,
    pytest.mark.rendering,
    pytest.mark.isaacsim_ci,
    pytest.mark.skipif(bool(_MISSING_MODULES), reason=f"requires optional modules: {', '.join(_MISSING_MODULES)}"),
    pytest.mark.ov,
]

if not _MISSING_MODULES:
    from isaaclab_ov.physics import OvPhysxCfg  # noqa: E402
    from isaaclab_ov.renderers import OVRTXRendererCfg  # noqa: E402
else:
    OVRTXRendererCfg = None
    OvPhysxCfg = None


def test_kinematic_rigid_object_scale_and_pose_are_rendered(monkeypatch: pytest.MonkeyPatch) -> None:
    """One shared OVStage supplies native physics clones and rendered poses, scale and calibration."""
    import ovphysx
    import ovrtx
    import ovstage
    from isaaclab_ov.renderers import ovrtx_renderer

    monkeypatch.delenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", raising=False)
    monkeypatch.setenv("ISAAC_LAB_SHARE_OVSTAGE", "1")
    copies, attached = [], []
    clone = ovstage.Stage.clone
    attach_physics = ovphysx.PhysX.attach_ovstage
    attach_renderer = ovrtx.Renderer.attach_ovstage

    def record_clone(stage, source, targets, **kwargs):
        copies.extend((source, target) for target in targets)
        return clone(stage, source, targets, **kwargs)

    def attach_physx(physics, stage, **kwargs):
        attached.append(stage)
        return attach_physics(physics, stage, **kwargs)

    def attach_rtx(renderer, stage):
        assert attached == [stage]
        return attach_renderer(renderer, stage)

    def reject_duplicate_scene(*args, **kwargs):
        pytest.fail("The renderer must borrow the populated shared stage")

    monkeypatch.setattr(ovstage.Stage, "clone", record_clone)
    monkeypatch.setattr(ovrtx.Renderer, "clone_usd", reject_duplicate_scene)
    monkeypatch.setattr(ovrtx_renderer, "export_stage_to_string", reject_duplicate_scene)
    monkeypatch.setattr(ovphysx.PhysX, "attach_ovstage", attach_physx)
    monkeypatch.setattr(ovrtx.Renderer, "attach_ovstage", attach_rtx)
    sim_cfg = SimulationCfg(device="cuda:0", gravity=(0.0, 0.0, 0.0), physics=OvPhysxCfg())

    @contextmanager
    def simulation():
        with build_simulation_context(sim_cfg=sim_cfg) as sim:
            yield sim
            from isaaclab_ov.cloner import OvPhysxReplicateContext, OvrtxReplicateContext, OvstageReplicateContext

            assert {OvPhysxReplicateContext, OvstageReplicateContext}.issubset(sim.clone_contexts)
            assert OvrtxReplicateContext not in sim.clone_contexts

    run_rigid_object_scale_and_pose_rendering_contract(
        RigidObjectRenderingBackend(
            name="OVPhysX + OVRTX shared stage",
            simulation_context_factory=simulation,
            renderer_cfg=OVRTXRendererCfg(),
            with_articulation=True,
        )
    )
    assert copies and len(copies) == len(set(copies))


def test_shared_stage_isolates_contacts_and_interleaves_rendering_with_gravity(monkeypatch, tmp_path):
    """Overlapping worlds retain distinct contacts, images, and lights across shared-stage writes."""
    import numpy as np
    import ovrtx
    import torch
    from isaaclab_ov.sensors import ContactSensorCfg
    from isaaclab_ppisp import PpispProcessorCfg

    from pxr import UsdPhysics

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.physics import PhysicsEvent
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg, ExposureCfg
    from isaaclab.utils import configclass, instantiate, replace

    monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", "1")
    monkeypatch.setenv("ISAAC_LAB_SHARE_OVSTAGE", "1")

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        dome = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Dome",
            spawn=sim_utils.DomeLightCfg(intensity=300.0, color=(0.8, 0.8, 0.8)),
        )
        body = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Body",
            spawn=sim_utils.CuboidCfg(
                size=(1.0, 1.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 3.5)),
        )
        floor = replace(
            body,
            prim_path="{ENV_REGEX_NS}/Floor",
            spawn=replace(body.spawn, rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5)),
        )
        camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Camera",
            height=32,
            width=32,
            data_types=["depth", "rgb"],
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 6.0), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
            renderer_cfg=OVRTXRendererCfg(temp_usd_dir=str(tmp_path)),
        )
        # Distinct viewpoints must remain independent when their products share a stage.
        other_camera = replace(
            camera,
            prim_path="{ENV_REGEX_NS}/OtherCamera",
            offset=replace(camera.offset, pos=(0.0, 0.0, 7.0)),
            data_types=["depth", "rgb", "rgb_hdr"],
            tensor_processors=[PpispProcessorCfg()],
            exposure=ExposureCfg(mode="neutral"),
            renderer_cfg=OVRTXRendererCfg(enable_shadows=True),
        )
        # Cameras can register their initialization callbacks before contact sensors.
        contact = ContactSensorCfg(
            prim_path="{ENV_REGEX_NS}/Body",
            filter_prim_paths_expr=["{ENV_REGEX_NS}/Floor"],
            history_length=1,
        )

    submissions = []
    native_step = ovrtx.Renderer.step

    def record_products(renderer, **kwargs):
        submissions.append(set(kwargs["render_products"]))
        return native_step(renderer, **kwargs)

    monkeypatch.setattr(ovrtx.Renderer, "step", record_products)
    cfg = SimulationCfg(device="cuda:0", dt=1 / 60, gravity=(0.0, 0.0, 0.0), physics=OvPhysxCfg())
    with build_simulation_context(sim_cfg=cfg) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=0.0), sim)
        sim.register_interactive_scene(scene)
        # Default-priority user callbacks run before cameras, including after forced reinitialization.
        sim.backend_manager.register_callback(
            lambda _: sim.backend_manager.set_gravity((0.0, 0.0, -10.0)), PhysicsEvent.PHYSICS_READY
        )
        try:
            # PPISP owns exposure before physics imports the camera into the shared scene.
            for prim in sim_utils.find_matching_prims(scene["other_camera"].cfg.prim_path, sim.stage):
                assert prim.GetAttribute("exposure:iso").Get() == 0.0
                assert prim.GetAttribute("omni:rtx:autoExposure:enabled").Get() is False
            # Full-stage consumers need authored copies, which prototype-only sharing cannot preserve.
            with monkeypatch.context() as full_stage:
                full_stage.setattr(sim.backend_manager, "_requires_full_stage", True)
                with pytest.raises(ValueError, match="full-stage"):
                    sim.reset()
            sim.reset()
            scene.reset()
            camera, other = scene["camera"], scene["other_camera"]
            assert camera._renderer.backend is other._renderer.backend
            assert sim.backend_manager.backend.stage is camera._renderer.scene.stage

            def capture_lighting():
                frames = []
                for _ in range(32):
                    sim.step_visualization()
                    camera.update(cfg.dt, force_recompute=True)
                    frames.append(camera.data.output["rgb"].torch[..., :3].cpu().numpy().copy())
                return np.asarray(frames, dtype=np.float32)

            baseline = capture_lighting()
            before = baseline[-8:].mean(axis=0)
            noise = np.abs(baseline - before).mean(axis=(2, 3, 4)).max(axis=0)
            renderer = camera._renderer
            with renderer.scene.query(["/World/envs/env_0/Dome"]) as query:
                renderer.scene.stage.write_attribute(
                    query,
                    "inputs:color",
                    ordinal=renderer.scene.ordinal,
                    tensors=np.asarray([[0.9, 0.02, 0.02]], dtype=np.float32),
                    is_array=False,
                ).wait()
                renderer.scene.stage.write_attribute(
                    query,
                    "inputs:intensity",
                    ordinal=renderer.scene.ordinal,
                    tensors=np.asarray([10000.0], dtype=np.float32),
                    is_array=False,
                ).wait()
            renderer.scene.commit()
            changed = capture_lighting()
            delta = np.abs(changed - before).mean(axis=(2, 3, 4))
            assert delta[-8:, 0].mean() > 15.0, f"Selected dome update was not rendered: {delta[-8:].mean(axis=0)}"
            assert np.all(delta[:, 1:] <= np.maximum(3.0, 4.0 * noise[1:])), (
                f"Dome update changed untouched views: peak={delta.max(axis=0)}, noise={noise}"
            )

            floor_pose = scene["floor"].data.root_link_pose_w.torch.clone()
            floor_pose[1, 2] += 1.0
            scene["floor"].write_root_pose_to_sim_index(root_pose=floor_pose)
            expected_vz = 0.0
            for step in range(60):
                gravity = -5.0 if 6 <= step < 12 else -10.0
                if step in (6, 12):
                    sim.backend_manager.set_gravity((0.0, 0.0, gravity))
                sim.step(visualize=False)
                scene.update(cfg.dt)
                expected_vz += gravity * cfg.dt
                if step in (5, 11, 17):
                    # Both bodies are still falling; a no-op gravity setter must fail this check.
                    torch.testing.assert_close(
                        scene["body"].data.root_link_lin_vel_w.torch[:, 2],
                        torch.full((2,), expected_vz, device=sim.device), atol=0.01, rtol=0.0,
                    )  # fmt: skip
                if step % 12 == 0:
                    sim.step_visualization()
                    assert torch.isfinite(camera.data.output["depth"].torch[:, 16, 16]).all()
            expected = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 2.5]], device="cuda:0")
            torch.testing.assert_close(scene["body"].data.root_link_pos_w.torch, expected, atol=0.02, rtol=0.0)

            def check_supporting_forces(mass: float) -> None:
                sensor = scene["contact"]
                assert sensor.contact_view.sensor_count == 2
                forces = torch.tensor([[[0.0, 0.0, mass * 10.0]]], device=sim.device).expand(2, -1, -1)
                torch.testing.assert_close(sensor.data.net_normal_forces_w.torch, forces, atol=0.5, rtol=0.0)
                torch.testing.assert_close(sensor.data.normal_force_matrix_w.torch[:, :, 0], forces, atol=0.5, rtol=0.0)

            check_supporting_forces(1.0)
            products = {
                path
                for sensor in (camera, other)
                for path in sensor._renderer.ready_render_product_paths(sensor._render_data)
            }
            assert submissions and all(submitted == products for submitted in submissions)
            for sensor in (camera, other):
                depth = sensor.data.output["depth"].torch[:, 16, 16, 0]
                torch.testing.assert_close(depth, sensor.cfg.offset.pos[2] - expected[:, 2] - 0.5, atol=0.02, rtol=0.0)
            # An ordinary non-soft reset retains the existing bindings and independent contacts.
            sim.reset()
            check_supporting_forces(1.0)
            for soft in (True, False):
                if not soft:
                    UsdPhysics.MassAPI(sim.stage.GetPrimAtPath("/World/envs/env_0/Body")).GetMassAttr().Set(2.0)
                    sim.stage.GetPrimAtPath("/World/envs/env_0/Body").GetAttribute("xformOp:scale").Set((1, 1, 2))
                    sim.backend_manager._request_stage_reload()
                sim.reset(soft=soft)
                scene.reset()
                sim.backend_manager.set_gravity((0.0, 0.0, 0.0))
                sim.step_visualization()
                scene.update(cfg.dt)
                torch.testing.assert_close(
                    camera.data.output["depth"].torch[:, 16, 16, 0] + 1.0,
                    other.data.output["depth"].torch[:, 16, 16, 0],
                )
                assert other.data.output["rgb"].torch.shape == (2, 32, 32, 3)
                assert torch.isfinite(other.data.output["rgb_hdr"].torch).all()
                if not soft:
                    torch.testing.assert_close(
                        scene["body"].data.body_mass.torch, torch.full((2, 1), 2.0, device="cuda:0")
                    )
                    for sensor in (camera, other):
                        torch.testing.assert_close(
                            sensor.data.output["depth"].torch[:, 16, 16, 0],
                            torch.full(
                                (2,),
                                sensor.cfg.offset.pos[2] - scene.cfg.body.init_state.pos[2] - 1.0,
                                device=sim.device,
                            ),
                            atol=0.02,
                            rtol=0.0,
                        )
                sim.backend_manager.set_gravity((0.0, 0.0, -10.0))
                for _ in range(120):
                    sim.step(visualize=False)
                    scene.update(cfg.dt)
                check_supporting_forces(1.0 if soft else 2.0)
        finally:
            sim.register_interactive_scene(None)
            scene["camera"]._invalidate_initialize_callback(None)
            scene["other_camera"]._invalidate_initialize_callback(None)


@pytest.mark.parametrize("stage_mode", ["renderer", "ovstage", "shared"])
def test_mounted_and_fixed_cameras_share_one_step_while_the_body_falls(monkeypatch, tmp_path, stage_mode):
    """One native step per physics step gives both cameras the current pose of the falling body."""
    import ovrtx
    import torch
    from isaaclab_ov.renderers.ovrtx_compat import requires_ovstage

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils import configclass, instantiate, replace

    if stage_mode != "ovstage" and requires_ovstage():
        pytest.skip("OVRTX 1.0 requires its own attached OVStage")
    monkeypatch.setenv("ISAAC_LAB_OVRTX_USE_OVSTAGE", str(int(stage_mode != "renderer")))
    monkeypatch.setenv("ISAAC_LAB_SHARE_OVSTAGE", str(int(stage_mode == "shared")))

    @configclass
    class SceneCfg(InteractiveSceneCfg):
        body = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Body",
            spawn=sim_utils.CuboidCfg(
                size=(1.0, 1.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=1.0),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 4.0)),
        )
        floor = replace(
            body,
            prim_path="{ENV_REGEX_NS}/Floor",
            spawn=replace(
                body.spawn,
                size=(3.0, 3.0, 1.0),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -0.5)),
        )
        fixed = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Fixed",
            height=32,
            width=32,
            data_types=["depth"],
            spawn=sim_utils.PinholeCameraCfg(clipping_range=(0.1, 20.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 6.0), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"),
            renderer_cfg=OVRTXRendererCfg(temp_usd_dir=str(tmp_path)),
        )
        # Below the body, looking at the floor.
        mounted = replace(
            fixed,
            prim_path="{ENV_REGEX_NS}/Body/Mounted",
            offset=replace(fixed.offset, pos=(0.0, 0.0, -0.6)),
        )

    steps = []
    native_step = ovrtx.Renderer.step
    monkeypatch.setattr(ovrtx.Renderer, "step", lambda *args, **kwargs: steps.append(1) or native_step(*args, **kwargs))
    cfg = SimulationCfg(device="cuda:0", dt=1 / 60, gravity=(0.0, 0.0, -10.0), physics=OvPhysxCfg())
    with build_simulation_context(sim_cfg=cfg) as sim:
        scene = instantiate(SceneCfg(num_envs=2, env_spacing=5.0), sim)
        sim.register_interactive_scene(scene)
        try:
            sim.reset()
            scene.reset()
            heights = []
            for _ in range(20):
                sim.step(visualize=False)
                scene.update(cfg.dt)
                steps.clear()
                fixed = scene["fixed"].data.output["depth"].torch[:, 16, 16, 0]
                mounted = scene["mounted"].data.output["depth"].torch[:, 16, 16, 0]
                assert len(steps) == 1
                height = scene["body"].data.root_link_pos_w.torch[:, 2]
                torch.testing.assert_close(fixed, 6.0 - height - 0.5, atol=0.01, rtol=0.0)
                torch.testing.assert_close(mounted, height - 0.6, atol=0.01, rtol=0.0)
                heights.append(height.clone())
            assert (heights[0] - heights[-1] > 0.4).all(), "The body must fall for the camera to follow"
        finally:
            sim.register_interactive_scene(None)
            for name in ("fixed", "mounted"):
                scene[name]._invalidate_initialize_callback(None)
