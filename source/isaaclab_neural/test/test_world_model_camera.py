# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A camera fed by the world-model backend."""

from types import SimpleNamespace

import pytest
import torch
import warp as wp
from isaaclab_neural.renderers import NeuralRenderer, NeuralRendererCfg

from isaaclab.renderers import RenderBufferKind, RenderBufferSpec
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim.spawners.sensors.sensors_cfg import PinholeCameraCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass

from .conftest import DT, FakeModel, H, J, N, T, W, world_model_sim


@configclass
class SceneCfg(InteractiveSceneCfg):
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Camera",
        update_period=0.0,
        height=H,
        width=W,
        data_types=["rgb"],
        frame_history_length=T,
        spawn=PinholeCameraCfg(focal_length=13.6, clipping_range=(0.001, 20.0)),
        renderer_cfg=NeuralRendererCfg(),
    )


@pytest.fixture
def world(tmp_path):
    with world_model_sim(tmp_path, envs_per_reset_record=1, split="validation") as sim:
        scene = InteractiveScene(SceneCfg(num_envs=N, env_spacing=1.0))
        sim.backend_manager.bind(N, J)
        sim.reset()
        sim.backend_manager.reset_envs(torch.ones(N, dtype=torch.bool))
        yield sim, scene


def advance(sim, scene, steps):
    """Step like an environment does: the observation reads the camera after every step."""
    for _ in range(steps):
        sim.backend_manager.joint_target.zero_()
        sim.step(render=False)
        scene.update(DT)
        scene["camera"].data


def test_the_start_frame_reaches_the_camera(world):
    sim, scene = world
    scene.update(DT)
    data = scene["camera"].data
    assert data.output["rgb"].torch[:, 0, 0, 0].tolist() == [200, 201]
    assert (data.frame_history["rgb"].torch[1] == 201).all()


def test_a_chunk_fills_the_history_and_rgb_is_its_last_frame(world):
    sim, scene = world
    advance(sim, scene, T)
    data = scene["camera"].data
    assert data.frame_history["rgb"].torch[:, :, 0, 0, 0].tolist() == [[10, 11, 12, 13]] * N
    assert torch.equal(data.output["rgb"].torch, data.frame_history["rgb"].torch[:, -1])
    assert (data.output["rgba"].torch[..., 3] == 255).all()
    assert data.frame_history_mask.torch.all()


def test_a_camera_is_bound_to_the_world_model_backend_and_must_match_the_model(tmp_path):
    # Another physics backend has no world-model frames to publish.
    renderer = NeuralRenderer(NeuralRendererCfg(), sim=SimpleNamespace(backend_manager=object(), device="cpu"))
    with pytest.raises(ValueError, match="neural physics backend"):
        renderer.create_render_data(SimpleNamespace(cfg=SceneCfg().camera, num_instances=N), data_path="/Render/A")
    # The camera is checked against the model when it binds, before any step, and must name an existing view.
    with world_model_sim(tmp_path) as sim:
        scene = InteractiveScene(  # kept alive until the camera initializes
            SceneCfg(num_envs=N, env_spacing=1.0).replace(camera=SceneCfg().camera.replace(frame_history_length=0))
        )
        sim.backend_manager.bind(N, J)
        with pytest.raises(ValueError, match="frame_history_length=4"):
            sim.reset()
        assert not scene["camera"].is_initialized


def test_each_camera_shows_the_view_it_selects_with_each_output(tmp_path):
    outputs = {**NeuralRendererCfg().outputs, RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32)}
    camera = SceneCfg().camera.replace(data_types=["rgb", "depth"])

    @configclass
    class TwoViewSceneCfg(InteractiveSceneCfg):
        left = camera.replace(
            prim_path="{ENV_REGEX_NS}/Left", renderer_cfg=NeuralRendererCfg(view="left", outputs=outputs)
        )
        right = camera.replace(
            prim_path="{ENV_REGEX_NS}/Right", renderer_cfg=NeuralRendererCfg(view="right", outputs=outputs)
        )

    with world_model_sim(
        tmp_path, envs_per_reset_record=1, split="validation", views=("left", "right"), outputs=("rgb", "depth")
    ) as sim:
        scene = InteractiveScene(TwoViewSceneCfg(num_envs=N, env_spacing=1.0))
        sim.backend_manager.bind(N, J)
        sim.reset()
        sim.backend_manager.reset_envs(torch.ones(N, dtype=torch.bool))
        scene.update(DT)
        # Each view starts from its own start image.
        assert scene["left"].data.output["rgb"].torch[:, 0, 0, 0].tolist() == [200, 201]
        assert scene["right"].data.output["rgb"].torch[:, 0, 0, 0].tolist() == [220, 221]
        for _ in range(T):
            sim.step(render=False)
            scene.update(DT)
        assert (scene["left"].data.output["rgb"].torch == 13).all()
        assert (scene["right"].data.output["rgb"].torch == 113).all()
        right = scene["right"].data
        assert torch.allclose(right.output["depth"].torch, torch.tensor(11.3))
        assert torch.equal(right.frame_history["depth"].torch[:, -1], right.output["depth"].torch)


def test_the_mask_is_clear_between_chunks(world):
    sim, scene = world
    advance(sim, scene, T + 1)
    data = scene["camera"].data
    assert not data.frame_history_mask.torch.any()
    assert data.frame_history["rgb"].torch[0, -1, 0, 0, 0] == 13


@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_stage_lifecycle_reads_commands_and_preserves_partial_gpu_resets(tmp_path, device):
    from isaaclab_neural.ovstage_data_cfg import AttributeBindingCfg, OvstageModelDataCfg
    from isaaclab_ov.renderers import OvstageImageRendererCfg

    bindings = OvstageModelDataCfg(
        inputs={
            name: AttributeBindingCfg(prim_path="/World/envs/env_.*/Camera", attribute=f"model:{name}")
            for name in ("joint_targets", "start_joint_state")
        },
        outputs={"camera/rgb": AttributeBindingCfg(prim_path="/World/envs/env_.*/Camera", attribute="sensor:rgb")},
    )
    cfg = SceneCfg(num_envs=N, env_spacing=1.0)
    cfg.camera.renderer_cfg = OvstageImageRendererCfg(chunk_length=T, attributes={"rgb": "sensor:rgb"})
    with world_model_sim(tmp_path, envs_per_reset_record=1, split="validation", device=device, data=bindings) as sim:
        scene = InteractiveScene(cfg)
        manager = sim.backend_manager
        manager.bind(N, J)
        sim.reset()
        manager.reset_envs(torch.ones(N, dtype=torch.bool, device=device))
        sim.forward()
        scene.update(DT)
        camera = scene["camera"]
        assert camera.data.output["rgb"].torch[:, 0, 0, 0].tolist() == [200, 201]
        for step in range(T):
            manager.joint_target.fill_(step + 1)
            sim.step(render=False)
            scene.update(DT)
        targets, start = FakeModel.steps[0]
        assert targets[:, :, 0].tolist() == [[1, 2, 3, 4]] * N
        assert start[:, 0].tolist() == pytest.approx([0.1, 0.2])
        data = camera.data
        assert data.frame_history["rgb"].torch[:, :, 0, 0, 0].tolist() == [[10, 11, 12, 13]] * N
        expected_times = [round(frame * DT * 1e9) for frame in range(1, T + 1)]
        assert data.info["rgb"]["time_ns"].tolist() == [expected_times] * N
        episode = data.info["rgb"]["episode"].clone()
        selected = torch.tensor([True, False], device=device)
        debug_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            manager.reset_envs(selected)
        finally:
            torch.cuda.set_sync_debug_mode(debug_mode)
        sim.forward()
        scene.update(DT)
        data = camera.data
        assert data.output["rgb"].torch[:, 0, 0, 0].tolist() == [200, 13]
        assert data.frame_history["rgb"].torch[0, :, 0, 0, 0].tolist() == [200] * T
        assert data.frame_history_mask.torch.tolist() == [True, False]
        assert (data.info["rgb"]["episode"] - episode).tolist() == [1, 0]
        assert data.info["rgb"]["time_ns"].tolist() == [[expected_times[-1]] * T, expected_times]
        advance(sim, scene, T)
        assert FakeModel.resets[-1][0] == [0]
        assert camera.data.output["rgb"].torch[:, 0, 0, 0].tolist() == [23, 23]
        # A second run in the same process: the camera updates before the run publishes, so it must not take the
        # previous run's later episodes and times, which would hide the new run's frames.
        manager.bind(N, J)
        sim.reset()
        scene.update(DT)
        camera.data
        manager.reset_envs(torch.ones(N, dtype=torch.bool, device=device))
        sim.forward()
        scene.update(DT)
        assert camera.data.output["rgb"].torch[:, 0, 0, 0].tolist() == [200, 201]
