# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State dynamics and multiple camera modalities through the real model, service and data boundaries."""

from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
from isaaclab_neural.models.remote import RemoteModelCfg, RemoteWorldModel
from isaaclab_neural.world_model import TensorSpec, WorldModel, WorldModelSpec

from isaaclab.test.utils import DeviceScope, test_devices

from .test_remote_model import fake_service

pytestmark = pytest.mark.kitless
T, H, W = 2, 3, 4

INPUTS = {
    "root_delta": TensorSpec((T, 3), "float32", "m", "world", "command"),
    "object_position": TensorSpec((3,), "float32", "m", "world", "state"),
}
OUTPUTS = {"robot/position": TensorSpec((T, 3), "float32", "m", "world", "state")}
for view in ("front", "wrist"):
    OUTPUTS[f"{view}/rgb"] = TensorSpec((T, H, W, 3), "uint8")
    OUTPUTS[f"{view}/depth"] = TensorSpec((T, H, W, 1), "float32", "m", "camera")
RESET = {"robot/position": TensorSpec((3,), "float32", "m", "world", "state")}


class StateModel(WorldModel):
    """Integrate root displacements; cameras encode distance from the robot to an object."""

    def __init__(self, count: int, device: str = "cpu"):
        self.position = torch.zeros(count, 3, device=device)
        self.inputs = {}

    def spec(self) -> WorldModelSpec:
        return WorldModelSpec(
            T,
            30,
            (H, W),
            inputs=tuple(INPUTS),
            views=("front", "wrist"),
            outputs=("rgb", "depth"),
            input_specs=INPUTS,
            output_specs=OUTPUTS,
            reset_specs=RESET,
            joint_state_source="predicted",
        )

    def reset(self, env_ids: list[int], images: dict, prompts: list[str], seeds: list[int]) -> None:
        self.position[env_ids] = images["robot"]["position"].to(self.position.device)

    def write(self, name: str, value: torch.Tensor) -> None:
        INPUTS[name].check(value, len(self.position), name)
        self.inputs[name] = value

    def update(self) -> None:
        position = self.position[:, None] + self.inputs["root_delta"].cumsum(1)
        distance = (position - self.inputs["object_position"][:, None]).norm(dim=-1)
        self.position.copy_(position[:, -1])
        self.result = {"robot/position": position}
        for index, view in enumerate(("front", "wrist")):
            depth = (distance + index)[:, :, None, None, None].expand(-1, -1, H, W, 1).contiguous()
            self.result[f"{view}/depth"] = depth
            self.result[f"{view}/rgb"] = depth.expand(-1, -1, -1, -1, 3).to(torch.uint8).contiguous()

    def read(self, view: str, output: str) -> torch.Tensor:
        return self.result[f"{view}/{output}"]

    def close(self) -> None:
        pass


class StateService:
    invalid_output = False
    capabilities = dict(
        device="cpu",
        chunk_length=T,
        fps=30,
        image_size=[H, W],
        max_envs=None,
        inputs={name: layout.to_dict() for name, layout in INPUTS.items()},
        outputs={name: layout.to_dict() for name, layout in OUTPUTS.items()},
        reset_inputs={name: layout.to_dict() for name, layout in RESET.items()},
    )

    def warmup(self) -> None:
        pass

    def open_session(self, num_envs: int):
        model = StateModel(num_envs)
        service = self

        class Session:
            def reset(self, env_ids, images, prompts, seeds):
                model.reset(
                    env_ids, {"robot": {"position": torch.from_numpy(images["robot/position"])}}, prompts, seeds
                )

            def step(self, inputs):
                for name, value in inputs.items():
                    model.write(name, torch.from_numpy(value))
                model.update()
                result = {name: model.read(*name.split("/", 1)) for name in service.capabilities["outputs"]}
                if service.invalid_output:
                    result["robot/position"] = result["robot/position"].to(torch.uint8)
                return result

            def close(self):
                model.close()

        return Session()

    def close(self) -> None:
        pass


@pytest.mark.parametrize("services", [0, 1, 2])
def test_state_and_multiview_chunks_preserve_partial_resets_locally_and_remotely(services: int) -> None:
    """Distinct paths: direct tensors, socket serialization, and sharding with reset ID remapping."""
    with ExitStack() as stack:
        endpoints = [stack.enter_context(fake_service(model=StateService()))[1] for _ in range(services)]
        model = RemoteWorldModel(RemoteModelCfg(endpoint=endpoints, timeout=5), 2, "cpu") if services else StateModel(2)
        stack.callback(model.close)
        model.reset([0, 1], {"robot": {"position": torch.tensor([[1.0, 0, 0], [10.0, 0, 0]])}}, ["", ""], [0, 1])
        delta = torch.zeros(2, T, 3)
        delta[:, :, 0] = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        model.write("root_delta", delta)
        model.write("object_position", torch.zeros(2, 3))
        model.update()
        torch.testing.assert_close(model.read("robot", "position")[:, :, 0], torch.tensor([[2.0, 3.0], [12.0, 14.0]]))
        torch.testing.assert_close(
            model.read("front", "depth")[:, :, 0, 0, 0], torch.tensor([[2.0, 3.0], [12.0, 14.0]])
        )
        assert model.read("wrist", "rgb")[:, :, 0, 0, 0].tolist() == [[3, 4], [13, 15]]
        assert model.read("front", "rgb").dtype == torch.uint8 and model.read("wrist", "depth").dtype == torch.float32
        model.reset([1], {"robot": {"position": torch.tensor([[20.0, 0, 0]])}}, [""], [2])
        model.update()
        torch.testing.assert_close(model.read("robot", "position")[:, :, 0], torch.tensor([[4.0, 5.0], [22.0, 24.0]]))


def test_services_reject_mismatched_output_contracts_before_opening() -> None:
    other = StateService()
    other.capabilities = {
        **other.capabilities,
        "outputs": {**other.capabilities["outputs"], "robot/position": TensorSpec((T, 4), "float32").to_dict()},
    }
    with fake_service(model=StateService()) as (_, first), fake_service(model=other) as (_, second):
        model = RemoteWorldModel(RemoteModelCfg(endpoint=[first, second], timeout=5), 2, "cpu")
        with pytest.raises(RuntimeError, match="outputs or reset"):
            model.spec()


def test_state_only_service_validates_output_before_publishing() -> None:
    service = StateService()
    service.capabilities = {key: value for key, value in service.capabilities.items() if key != "image_size"}
    service.capabilities["outputs"] = {"robot/position": OUTPUTS["robot/position"].to_dict()}
    with fake_service(model=service) as (_, endpoint):
        model = RemoteWorldModel(RemoteModelCfg(endpoint=endpoint, timeout=5), 1, "cpu")
        try:
            model.reset([0], {"robot": {"position": torch.zeros(1, 3)}}, [""], [0])
            model.write("root_delta", torch.ones(1, T, 3))
            model.write("object_position", torch.zeros(1, 3))
            assert model.spec().image_size is None
            model.update()
            torch.testing.assert_close(
                model.read("robot", "position"), torch.tensor([[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]])
            )
            service.invalid_output = True
            with pytest.raises(RuntimeError, match="robot/position.*float32"):
                model.update()
            with pytest.raises(RuntimeError, match="closed or failed"):
                model.update()
        finally:
            model.close()


@pytest.mark.ov
@pytest.mark.parametrize("device", test_devices(DeviceScope.CPU_AND_DEFAULT_CUDA))
def test_simulation_bindings_preserve_chunks_and_reject_results_from_a_reset_episode(device: str) -> None:
    import warp as wp
    from isaaclab_neural.ovstage_data import AttributeBinding, OvstageModelData
    from isaaclab_ov.renderers import OvstageImageRenderer, OvstageImageRendererCfg
    from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg

    from isaaclab.renderers import CameraRenderSpec, RenderBufferKind, RenderBufferSpec
    from isaaclab.sensors import CameraCfg
    from isaaclab.sensors.camera.camera_data import CameraData

    stage = OvstageBackend(OvstageBackendCfg())
    try:
        paths = tuple(f"/World/env_{i}/Robot" for i in range(2))
        inputs = {name: AttributeBinding(paths, "model:" + name, layout) for name, layout in INPUTS.items()}
        outputs = {
            name: AttributeBinding(
                tuple(f"/World/env_{i}/{name.split('/')[0]}" for i in range(2)), "sensor:" + name.split("/")[1], layout
            )
            for name, layout in OUTPUTS.items()
        }
        model = StateModel(2, device)
        data = OvstageModelData(stage, model, inputs, outputs, device)
        source = {
            "root_delta": torch.tensor([[[1.0, 0, 0]] * T, [[2.0, 0, 0]] * T], device=device),
            "object_position": torch.zeros(2, 3, device=device),
        }
        for name, value in source.items():
            with stage.query(paths) as query:
                stream = torch.cuda.current_stream(device).cuda_stream if value.is_cuda else None
                stage.stage.write_attribute(
                    query,
                    stage.paths.intern_token(inputs[name].attribute),
                    stage.ordinal,
                    list(value.flatten(1).unbind()),
                    is_array=True,
                    cuda_stream=stream,
                ).wait()
        stage.commit()
        data.reset(
            [0, 1], {"robot": {"position": torch.tensor([[1.0, 0, 0], [10.0, 0, 0]], device=device)}}, ["", ""], [0, 1]
        )
        # Read the latest snapshot: the runtime only promises retention of each attribute's latest value.
        data.step(stage.ordinal - 1, torch.tensor([[10, 20], [10, 20]], device=device))
        cfg = OvstageImageRendererCfg(
            chunk_length=T,
            attributes={"rgb": "sensor:rgb", "depth": "sensor:depth"},
            outputs={
                RenderBufferKind.RGB: RenderBufferSpec(3, wp.uint8),
                RenderBufferKind.DEPTH: RenderBufferSpec(1, wp.float32),
            },
        )
        camera_cfg = CameraCfg(
            prim_path="/World/env_.*/front",
            height=H,
            width=W,
            data_types=["rgb", "depth"],
            frame_history_length=T,
            renderer_cfg=cfg,
        )
        renderer = OvstageImageRenderer(cfg, sim=SimpleNamespace(get_backends=lambda _: [stage]))
        render_data = "/Render/Front"
        renderer.create_render_data(
            CameraRenderSpec(
                cfg=camera_cfg,
                device=device,
                num_instances=2,
                camera_prim_paths=outputs["front/rgb"].prim_paths,
                view_count=2,
            ),
            data_path=render_data,
        )
        camera = CameraData.allocate(["rgb", "depth"], H, W, 2, device, cfg.supported_output_types(), history_length=T)
        renderer.set_outputs(render_data, camera.output)
        renderer.read_output(render_data, camera)
        assert camera.frame_history["rgb"].torch[:, :, 0, 0, 0].tolist() == [[2, 3], [12, 14]]
        assert camera.output["depth"].torch[:, 0, 0, 0].tolist() == [3.0, 14.0]
        assert camera.info["depth"]["time_ns"].tolist() == [[10, 20], [10, 20]]
        renderer.read_output(render_data, camera)
        assert not camera.frame_history_mask.torch.any(), "Repeated reads must not invent new samples."
        old_generation = data.episode.clone()
        delayed = {name: value + 1 for name, value in data.values.items()}
        data.reset([1], {"robot": {"position": torch.zeros(1, 3, device=device)}}, [""], [2])
        renderer.read_output(render_data, camera)
        assert camera.info["rgb"]["valid"].tolist() == [True, False]
        assert camera.frame_history["rgb"].torch[1].count_nonzero() == 0
        data.publish(delayed, old_generation, torch.tensor([[30, 40], [30, 40]], device=device))
        renderer.read_output(render_data, camera)
        assert camera.output["rgb"].torch[:, 0, 0, 0].tolist() == [4, 0]
        assert camera.frame_history_mask.torch.tolist() == [True, False]
        data.step(stage.ordinal - 1, torch.tensor([[50, 60], [50, 60]], device=device))
        renderer.read_output(render_data, camera)
        assert camera.output["depth"].torch[:, 0, 0, 0].tolist() == [5.0, 4.0]
        assert camera.info["rgb"]["episode"].tolist() == [1, 2]
        data.publish(delayed, data.episode.clone(), torch.tensor([[30, 40], [30, 40]], device=device))
        renderer.read_output(render_data, camera)
        assert camera.output["depth"].torch[:, 0, 0, 0].tolist() == [5.0, 4.0]
        assert not camera.frame_history_mask.torch.any(), "An older chunk must not rewind an active episode."
    finally:
        stage.close()
