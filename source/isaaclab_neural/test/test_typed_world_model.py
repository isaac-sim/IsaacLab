# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State dynamics and multiple camera modalities through the real model, service and data boundaries."""

from contextlib import ExitStack

import pytest
import torch
from isaaclab_neural.models.remote import RemoteModelCfg, RemoteWorldModel
from isaaclab_neural.world_model import TensorSpec, WorldModel, WorldModelSpec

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
