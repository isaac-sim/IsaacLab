# Copyright (c) 2025-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Resets of the neural-network actuators by environment mask, recorded in a CUDA graph."""

import contextlib

import pytest
import torch
import warp as wp

from isaaclab.actuators import ActuatorNetLSTMCfg, ActuatorNetMLPCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import instantiate
from isaaclab.utils.types import ArticulationActions

pytestmark = pytest.mark.kitless


class _TorqueLSTM(torch.nn.Module):
    """LSTM network shaped like the ANYdrive checkpoints: two LSTM layers and a linear torque head."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lstm = torch.nn.LSTM(input_size=2, hidden_size=4, num_layers=2, batch_first=True)
        self.linear = torch.nn.Linear(4, 1)

    def forward(
        self, x: torch.Tensor, hc: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        y, hc = self.lstm(x, hc)
        return torch.squeeze(self.linear(y)), hc


class _SqueezeHeadMLP(torch.nn.Module):
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Use the newest position error, with a scalar result only for a single joint sample.
        return features[:, :1].squeeze()


class _CumsumHeadLinear(torch.nn.Linear):
    """The linear network with a head that sums its single output cumulatively, which exports to CumSum, an operator
    Warp-NN lacks."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x, self.weight, self.bias).cumsum(dim=1)


def _feature_torque_mlp(num_features: int, network_class: type[torch.nn.Linear] = torch.nn.Linear) -> torch.nn.Linear:
    """A linear network that gives every packed history feature a distinct weight in the requested torque."""
    network = network_class(num_features, 1)
    with torch.no_grad():
        network.weight.copy_(torch.arange(1.0, num_features + 1).unsqueeze(0))
        network.bias.zero_()
    return network


class _CumsumHeadLSTM(_TorqueLSTM):
    """The LSTM with a head that sums its single time step cumulatively, which exports to CumSum, an operator
    Warp-NN lacks."""

    def forward(
        self, x: torch.Tensor, hc: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        y, hc = self.lstm(x, hc)
        return torch.squeeze(self.linear(y).cumsum(dim=1)), hc


def _lstm_sample(network: torch.nn.Module, batch: int) -> tuple:
    state = torch.zeros(network.lstm.num_layers, batch, network.lstm.hidden_size)
    return torch.zeros(batch, 1, 2), (state, state)


def _export_onnx(network: torch.nn.Module, path):
    """Export ``network`` to ONNX: an MLP with names of its own, an LSTM with the names the actuator looks up."""
    if isinstance(network, torch.nn.Linear):
        sample, (inputs, outputs) = (torch.zeros(1, network.in_features),), (["obs"], ["act"])
    else:
        sample, (inputs, outputs) = _lstm_sample(network, batch=1), (["input", "h0", "c0"], ["torque", "h1", "c1"])
    # the LSTM states put their batch second, after the layers
    axes = {name: {1 if name[0] in "hc" else 0: "batch"} for name in inputs + outputs}
    torch.onnx.export(
        network, sample, str(path), input_names=inputs, output_names=outputs, dynamic_axes=axes, dynamo=False
    )


def _actuator(cfg_class, network: torch.nn.Module, tmp_path, device: str, network_format: str = "pt", **cfg):
    """Build the actuator from ``network`` saved as a scripted (``pt``) or ``traced`` TorchScript file, or as an ONNX
    file (``onnx``)."""
    network_file = tmp_path / f"network.{'onnx' if network_format == 'onnx' else 'pt'}"
    if network_format == "onnx":
        _export_onnx(network, network_file)
    elif network_format == "traced":
        torch.jit.trace(network, _lstm_sample(network, batch=2)).save(str(network_file))
    else:
        torch.jit.script(network).save(str(network_file))
    cfg = cfg_class(
        joint_names_expr=["joint_.*"],
        network_file=str(network_file),
        saturation_effort=120.0,
        actuator_effort_limit=80.0,
        actuator_velocity_limit=7.5,
        **cfg,
    )
    return instantiate(cfg, joint_names=["joint_0", "joint_1"], joint_ids=[0, 1], num_envs=3, device=device)


def _dc_motor_clip(actuator, effort: torch.Tensor, joint_vel: torch.Tensor) -> torch.Tensor:
    """The DC motor's torque-speed clip, written with Torch as a reference independent of the actuator's kernel."""
    vel = joint_vel.clamp(-actuator._vel_at_effort_lim, actuator._vel_at_effort_lim)
    top = actuator._saturation_effort * (1.0 - vel / actuator.actuator_velocity_limit)
    bottom = actuator._saturation_effort * (-1.0 - vel / actuator.actuator_velocity_limit)
    return effort.clamp(
        bottom.clamp(min=-actuator.actuator_effort_limit), top.clamp(max=actuator.actuator_effort_limit)
    )


def _record_masked_reset(actuator, mask: wp.array) -> wp.Graph:
    """A CUDA graph of the actuator's reset of the masked environments; the graph reads ``mask`` when it replays."""
    with wp.ScopedCapture(mask.device) as capture:
        actuator.reset(env_mask=mask)
    return capture.graph


def _assert_masked_zero(state: torch.Tensor, env_dim: int):
    """Environments 0 and 2 (masked) are zero and environment 1 keeps its value of one."""
    masked, kept = state.index_select(env_dim, torch.tensor([0, 2], device=state.device)), state.select(env_dim, 1)
    assert torch.equal(masked, torch.zeros_like(masked))
    assert torch.equal(kept, torch.ones_like(kept))


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_lstm_masked_reset_replays_from_a_cuda_graph(tmp_path, device):
    actuator = _actuator(ActuatorNetLSTMCfg, _TorqueLSTM(), tmp_path, device)
    mask = wp.array([True, False, True], dtype=wp.bool, device=device)
    graph = _record_masked_reset(actuator, mask)
    for _ in range(3):
        actuator.sea_hidden_state.fill_(1.0)
        actuator.sea_cell_state.fill_(1.0)
        wp.capture_launch(graph)
        _assert_masked_zero(actuator.sea_hidden_state_per_env, env_dim=1)
        _assert_masked_zero(actuator.sea_cell_state_per_env, env_dim=1)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
def test_mlp_masked_reset_replays_from_a_cuda_graph_while_the_history_moves(tmp_path, device):
    """A recorded reset changes the next computed torque only for the environments in its current mask."""
    torch_stream = torch.cuda.Stream(device=device)
    stream = wp.stream_from_torch(torch_stream)
    with torch.cuda.stream(torch_stream), wp.ScopedStream(stream):
        actuator = _actuator(
            ActuatorNetMLPCfg,
            _feature_torque_mlp(6),
            tmp_path,
            device,
            input_idx=[0, 1, 2],
            pos_scale=1.0,
            vel_scale=1.0,
            torque_scale=1.0,
            input_order="pos_vel",
        )
        mask = torch.tensor([True, False, True], device=device)
        capture_stream = wp.Stream(device=device)
        # The reset belongs to the Warp capture even though Torch is on a different stream.
        capture_stream.wait_stream(stream)
        with wp.ScopedStream(capture_stream, sync_enter=False):
            graph = _record_masked_reset(actuator, wp.from_torch(mask))
        zeros = torch.zeros(3, 2, device=device)
        ones = torch.ones_like(zeros)
        for _ in range(3):
            # Fill the history with ones before replaying the same reset graph with a different mask.
            for _ in range(3):
                actuator.compute(ArticulationActions(joint_positions=ones), zeros, ones)
            mask.logical_not_()
            capture_stream.wait_stream(stream)
            wp.capture_launch(graph, stream=capture_stream)
            stream.wait_stream(capture_stream)
            actuator.compute(ArticulationActions(joint_positions=zeros), zeros, zeros)
            # The new sample is zero. The two older samples contribute 2 + 3 + 5 + 6 when kept.
            expected = torch.where(mask, 0.0, 16.0).unsqueeze(1).expand(-1, 2)
            torch.testing.assert_close(actuator.computed_effort, expected)


@pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))
@pytest.mark.parametrize("model", ["mlp", "lstm"])
def test_compute_replays_from_a_warp_graph(tmp_path, device, model):
    """A Warp graph records the whole torque computation, network and clip included, with no Torch work in it.

    The graph is recorded on Warp's own stream, apart from Torch's, so any Torch operation in ``compute`` would run
    once at recording time instead of being replayed. The LSTM states carry over from one replay to the next.
    """
    if model == "mlp":
        cfg_class, network = ActuatorNetMLPCfg, _feature_torque_mlp(6)
        cfg = {
            "input_idx": [0, 1, 2],
            "pos_scale": 1.0,
            "vel_scale": 1.0,
            "torque_scale": 40.0,
            "input_order": "pos_vel",
        }
    else:
        cfg_class, network, cfg = ActuatorNetLSTMCfg, _TorqueLSTM(), {}
    eager = _actuator(cfg_class, network, tmp_path, device, **cfg)
    recorded = _actuator(cfg_class, network, tmp_path, device, **cfg)
    target, position, velocity = (torch.zeros(3, 2, device=device) for _ in range(3))
    torch.cuda.synchronize(device)
    with wp.ScopedCapture(device) as capture:
        recorded.compute(ArticulationActions(joint_positions=target), position, velocity)
    for _ in range(4):
        for tensor in (target, position, velocity):
            tensor.copy_(torch.randn(3, 2, device=device))
        eager.compute(ArticulationActions(joint_positions=target.clone()), position, velocity)
        torch.cuda.synchronize(device)
        wp.capture_launch(capture.graph)
        wp.synchronize_device(device)
        torch.testing.assert_close(recorded.computed_effort, eager.computed_effort)
        torch.testing.assert_close(recorded.applied_effort, eager.applied_effort)


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize("network_format", ["pt", "traced", "onnx", "torch-fallback"])
def test_lstm_state_carries_across_steps(tmp_path, device, network_format):
    """Computed torque follows the network with its hidden and cell states carried from step to step and zeroed by
    partial resets, with a scripted or traced TorchScript or an ONNX network file, and with Torch running a
    TorchScript network that Warp-NN cannot run; the applied torque is clipped to the DC motor's torque-speed curve."""
    if network_format == "torch-fallback":
        network = _CumsumHeadLSTM()
        with pytest.warns(FutureWarning, match="CumSum"):
            actuator = _actuator(ActuatorNetLSTMCfg, network, tmp_path, device)
        assert not actuator.capturable and type(actuator).capturable
    else:
        network = _TorqueLSTM()
        actuator = _actuator(ActuatorNetLSTMCfg, network, tmp_path, device, network_format)
    network = network.to(device)
    state = (torch.zeros(2, 6, 4, device=device), torch.zeros(2, 6, 4, device=device))
    joints = torch.arange(6.0, device=device).reshape(3, 2)
    for step in range(6):
        if step == 3:
            actuator.reset(env_ids=torch.tensor([0, 2], dtype=torch.int32, device=device))
            for s in state:
                s.view(2, 3, 2, 4)[:, [0, 2]] = 0.0
        position = joints * 0.1 + step * 0.05
        desired = position + joints * 0.03 + step * 0.07
        velocity = joints * 0.2 - step * 0.03
        x = torch.stack([(desired - position).flatten(), velocity.flatten()], dim=1).unsqueeze(1)
        with torch.no_grad():
            torque, state = network(x, state)
        expected = torque.reshape(3, 2)
        actuator.compute(ArticulationActions(joint_positions=desired), position, velocity)
        torch.testing.assert_close(actuator.computed_effort, expected)
        torch.testing.assert_close(actuator.applied_effort, _dc_motor_clip(actuator, expected, velocity))


def test_lstm_torchscript_falls_back_when_warmup_produces_scalar_torque(tmp_path):
    """The one-joint actuator can compute torque even if Warp-NN cannot prepare its scalar output."""
    network = _TorqueLSTM()
    checkpoint = tmp_path / "scalar_torque.pt"
    torch.jit.script(network).save(str(checkpoint))
    cfg = ActuatorNetLSTMCfg(
        joint_names_expr=["joint"],
        network_file=str(checkpoint),
        saturation_effort=120.0,
        actuator_effort_limit=80.0,
        actuator_velocity_limit=7.5,
    )
    with pytest.warns(FutureWarning, match=r"Squeeze: scalar"):
        actuator = instantiate(cfg, joint_names=["joint"], joint_ids=[0], num_envs=1, device="cpu")
    assert not actuator.capturable

    zeros = torch.zeros(1, 1)
    target = torch.full((1, 1), 0.1)
    state = torch.zeros(network.lstm.num_layers, 1, network.lstm.hidden_size)
    reference_state = (state, state)
    for _ in range(3):
        with torch.inference_mode():
            expected, reference_state = network(torch.stack((target, zeros), dim=-1), reference_state)
        control = ArticulationActions(joint_positions=target.clone())
        result = actuator.compute(control, zeros, zeros)
        torch.testing.assert_close(result.joint_efforts, expected.reshape(1, 1))


def test_lstm_names_the_onnx_file_when_warmup_fails(tmp_path):
    """An ONNX-only actuator reports the filename and scalar output failure during preparation."""
    checkpoint = tmp_path / "scalar_torque.onnx"
    _export_onnx(_TorqueLSTM(), checkpoint)
    cfg = ActuatorNetLSTMCfg(
        joint_names_expr=["joint"],
        network_file=str(checkpoint),
        saturation_effort=120.0,
        actuator_effort_limit=80.0,
        actuator_velocity_limit=7.5,
    )
    with pytest.raises(ValueError, match=r"scalar_torque[.]onnx.*Squeeze: scalar") as error:
        instantiate(cfg, joint_names=["joint"], joint_ids=[0], num_envs=1, device="cpu")
    assert isinstance(error.value.__cause__, NotImplementedError)


def test_lstm_names_the_onnx_file_warp_nn_cannot_run(tmp_path):
    """An ONNX network with an operator Warp-NN does not support, which no Torch module can run instead, fails to
    load with an error that names the network file and the operator."""
    with pytest.raises(ValueError, match="CumSum") as error:
        _actuator(ActuatorNetLSTMCfg, _CumsumHeadLSTM(), tmp_path, "cpu", "onnx")
    assert str(tmp_path) in str(error.value)


@pytest.mark.parametrize("num_envs", [1, 2])
def test_mlp_computes_torque_after_scalar_warmup_fallback(tmp_path, num_envs):
    checkpoint = tmp_path / "squeezed_torque.pt"
    torch.jit.script(_SqueezeHeadMLP()).save(str(checkpoint))
    cfg = ActuatorNetMLPCfg(
        joint_names_expr=["joint"],
        network_file=str(checkpoint),
        saturation_effort=120.0,
        actuator_effort_limit=80.0,
        actuator_velocity_limit=7.5,
        input_idx=[0],
        pos_scale=1.0,
        vel_scale=1.0,
        torque_scale=2.0,
        input_order="pos_vel",
    )
    with pytest.warns(FutureWarning, match=r"Squeeze: scalar") if num_envs == 1 else contextlib.nullcontext():
        actuator = instantiate(cfg, joint_names=["joint"], joint_ids=[0], num_envs=num_envs, device="cpu")
    assert actuator.capturable == (num_envs > 1)

    target = torch.arange(1, num_envs + 1, dtype=torch.float32).unsqueeze(1) * 0.25
    zeros = torch.zeros_like(target)
    result = actuator.compute(ArticulationActions(joint_positions=target), zeros, zeros)
    torch.testing.assert_close(result.joint_efforts, target * 2.0)


def test_mlp_rejects_invalid_history_before_loading_checkpoint(tmp_path):
    """The configured history error takes precedence over checkpoint I/O."""
    cfg = ActuatorNetMLPCfg(
        joint_names_expr=["joint_.*"],
        network_file=str(tmp_path / "missing-network.pt"),
        saturation_effort=120.0,
        actuator_effort_limit=80.0,
        actuator_velocity_limit=7.5,
        input_idx=[0, -2],
        pos_scale=1.0,
        vel_scale=1.0,
        torque_scale=1.0,
        input_order="pos_vel",
    )
    with pytest.raises(IndexError, match="MLP actuator history indices"):
        instantiate(cfg, joint_names=["joint_0", "joint_1"], joint_ids=[0, 1], num_envs=3, device="cpu")


@pytest.mark.parametrize("device", test_devices())
@pytest.mark.parametrize(
    "input_idx,input_order,network_format",
    [([0, 1, 2], "pos_vel", "pt"), ([3, 0, -2, 3], "vel_pos", "onnx"), ([0, 1, 2], "vel_pos", "torch-fallback")],
)
def test_mlp_history_keeps_its_window(tmp_path, device, input_idx, input_order, network_format):
    """Computed torque follows the selected zero-padded history across wraparound and partial resets, with a
    TorchScript or an ONNX network file, and with Torch running a TorchScript network that Warp-NN cannot run; the
    applied torque is clipped to the DC motor's torque-speed curve."""
    is_torch_fallback = network_format == "torch-fallback"
    network = _feature_torque_mlp(2 * len(input_idx), _CumsumHeadLinear if is_torch_fallback else torch.nn.Linear)
    with pytest.warns(FutureWarning, match="CumSum") if is_torch_fallback else contextlib.nullcontext():
        actuator = _actuator(
            ActuatorNetMLPCfg,
            network,
            tmp_path,
            device,
            network_format,
            input_idx=input_idx,
            pos_scale=-0.3,
            vel_scale=1.25,
            torque_scale=20.0,
            input_order=input_order,
        )
    network = network.to(device)
    clipped = False
    length = max(input_idx) + 1
    position_history = torch.zeros(3, length, 2, device=device)
    velocity_history = torch.zeros_like(position_history)
    joints = torch.arange(6.0, device=device).reshape(3, 2)
    pos_scale, vel_scale = -0.3, 1.25
    for step in range(8):
        if step == 3:
            actuator.reset(env_ids=torch.tensor([0, 2], dtype=torch.int32, device=device))
            position_history[[0, 2]] = 0.0
            velocity_history[[0, 2]] = 0.0
        elif step == 5:
            actuator.reset(env_ids=slice(1, None))
            position_history[1:] = 0.0
            velocity_history[1:] = 0.0
        elif step == 6:
            pos_scale, vel_scale = 0.6, -0.75
            actuator.cfg.pos_scale, actuator.cfg.vel_scale = pos_scale, vel_scale
        position = joints * 0.1 + step * 0.05
        desired = position + joints * 0.03 + step * 0.07
        velocity = joints * 0.2 - step * 0.03
        position_history = position_history.roll(1, 1)
        velocity_history = velocity_history.roll(1, 1)
        position_history[:, 0] = desired - position
        velocity_history[:, 0] = velocity
        pos_features = torch.stack([position_history[:, index] for index in input_idx], dim=2).reshape(6, -1)
        vel_features = torch.stack([velocity_history[:, index] for index in input_idx], dim=2).reshape(6, -1)
        if input_order == "pos_vel":
            features = torch.cat([pos_features * pos_scale, vel_features * vel_scale], dim=1)
        else:
            features = torch.cat([vel_features * vel_scale, pos_features * pos_scale], dim=1)
        expected = network(features).detach().reshape(3, 2) * 20.0
        actuator.compute(ArticulationActions(joint_positions=desired), position, velocity)
        torch.testing.assert_close(actuator.computed_effort, expected)
        torch.testing.assert_close(actuator.applied_effort, _dc_motor_clip(actuator, expected, velocity))
        clipped |= not torch.equal(actuator.applied_effort, actuator.computed_effort)
    assert clipped
