# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Neural network models for actuators.

Currently, the following models are supported:

* Multi-Layer Perceptron (MLP)
* Long Short-Term Memory (LSTM)

"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
import warp as wp
from warp_nn.runtime import OnnxRuntime

from ..utils import index_fill_
from ..utils.assets import read_file
from ..utils.io import export_torchscript_to_onnx, load_onnx_model
from ..utils.types import ArticulationActions
from ..utils.warp.memory import make_masked_fill
from .actuator_kernels import scale_and_clip_torque, update_mlp_history, write_lstm_input
from .actuator_pd import DCMotor

if TYPE_CHECKING:
    from .actuator_net_cfg import ActuatorNetLSTMCfg, ActuatorNetMLPCfg


class ActuatorNetBase(DCMotor):
    """A DC motor whose torque comes from a network that Warp-NN runs, so a Warp graph can record its compute.

    The efforts are written by Warp kernels into preallocated Warp buffers; the actuator's effort attributes are
    Torch views of them.
    """

    def __init__(self, cfg: ActuatorNetLSTMCfg | ActuatorNetMLPCfg, *args, **kwargs):
        if cfg.network_file is None:
            raise ValueError("network_file must be provided for the Isaac Lab neural actuator model.")
        super().__init__(cfg, *args, **kwargs)
        self._computed_effort = wp.zeros((self._num_envs, self.num_joints), dtype=wp.float32, device=self._device)
        self.computed_effort = wp.to_torch(self._computed_effort)

    def _load_network(self, input_names: list[str], output_names: list[str]) -> OnnxRuntime:
        """Load the network file as an ONNX model and build its Warp-NN runtime.

        An ONNX file is read as it is. A TorchScript file is exported to ONNX with ``input_names`` and
        ``output_names``, traced with the inputs :meth:`_export_sample` builds for this actuator.

        Raises:
            ValueError: If Warp-NN does not support an operator of the network.
        """
        if self.cfg.network_file.endswith(".onnx"):
            model = load_onnx_model(self.cfg.network_file)
        else:
            module = torch.jit.load(read_file(self.cfg.network_file), map_location=self._device).eval()
            sample = self._export_sample(module)
            model = export_torchscript_to_onnx(module, sample, input_names=input_names, output_names=output_names)
        try:
            return OnnxRuntime(model, device=self._device)
        except NotImplementedError as error:
            raise ValueError(
                f"Warp-NN cannot run the network in '{self.cfg.network_file}': {error}. Rewrite the operation and"
                " export the network again; for example, an LSTM head that takes its time step by indexing"
                " (out[:, -1]) exports to Gather, while out.squeeze(1) exports to Squeeze."
            ) from error

    def _export_sample(self, module: torch.jit.ScriptModule) -> tuple:
        """Inputs that trace the TorchScript network for its ONNX export, sized for this actuator."""
        raise NotImplementedError

    def _apply_torque(
        self, control_action: ArticulationActions, torque: wp.array, joint_vel: torch.Tensor, torque_scale: float
    ) -> ArticulationActions:
        """Scale the network torque, clip it to the motor limits, and return it as the joint efforts."""
        wp.launch(
            scale_and_clip_torque,
            dim=(self._num_envs, self.num_joints),
            inputs=[
                torque.reshape((self._num_envs * self.num_joints,)),
                wp.from_torch(joint_vel),
                torque_scale,
                *self._motor_limits,
            ],
            outputs=[self._computed_effort, self._applied_effort],
            device=self._device,
        )
        control_action.joint_efforts = self.applied_effort
        control_action.joint_positions = None
        control_action.joint_velocities = None
        return control_action


class ActuatorNetLSTM(ActuatorNetBase):
    """Actuator model based on recurrent neural network (LSTM).

    Unlike the MLP implementation :cite:t:`hwangbo2019learning`, this class implements
    the learned model as a temporal neural network (LSTM) based on the work from
    :cite:t:`rudin2022learning`. This removes the need of storing a history as the
    hidden states of the recurrent network captures the history. The model is loaded
    from an ONNX file, or from a TorchScript file exported to ONNX, and runs with Warp-NN.

    Note:
        Only the desired joint positions are used as inputs to the network.
    """

    cfg: ActuatorNetLSTMCfg
    """The configuration of the actuator model."""

    def __init__(self, cfg: ActuatorNetLSTMCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        batch = self._num_envs * self.num_joints
        input_names, output_names = ["input", "h0", "c0"], ["torque", "h1", "c1"]

        # load the network as an ONNX model and run it with Warp-NN, so that a CUDA graph can record the inference
        self.network = self._load_network(input_names, output_names)
        # the inputs and outputs are looked up by name: the input, then the hidden and cell states and their updates
        inputs = {spec.name: spec for spec in self.network.inputs}
        outputs = {spec.name for spec in self.network.outputs}
        if set(inputs) != set(input_names) or outputs != set(output_names):
            raise ValueError(
                f"The LSTM network in '{cfg.network_file}' must take the inputs {input_names} and return the outputs"
                f" {output_names}; it takes {list(inputs)} and returns {sorted(outputs)}."
            )

        # create buffers for the network input and the LSTM states, one row per (env, joint)
        num_layers, _, hidden_dim = inputs["h0"].shape
        self._network_input = wp.zeros((batch, 1, 2), dtype=wp.float32, device=self._device)
        self._hidden_state = wp.zeros((num_layers, batch, hidden_dim), dtype=wp.float32, device=self._device)
        self._cell_state = wp.zeros_like(self._hidden_state)
        self._network_inputs = {"input": self._network_input, "h0": self._hidden_state, "c0": self._cell_state}
        # run the network once: Warp-NN allocates its outputs and loads its kernels, which a CUDA graph cannot record
        self.network.prepare(self._network_inputs)
        # Torch views of the buffers; the per-env views reshape without changing the memory layout
        self.sea_input = wp.to_torch(self._network_input)
        self.sea_hidden_state = wp.to_torch(self._hidden_state)
        self.sea_cell_state = wp.to_torch(self._cell_state)
        layer_shape_per_env = (num_layers, self._num_envs, self.num_joints, hidden_dim)
        self.sea_hidden_state_per_env = self.sea_hidden_state.view(layer_shape_per_env)
        self.sea_cell_state_per_env = self.sea_cell_state.view(layer_shape_per_env)
        # Warp views of the states per env, (layers, envs, joints * hidden), for the masked reset
        self._states_per_env = tuple(
            state.reshape((num_layers, self._num_envs, -1)) for state in (self._hidden_state, self._cell_state)
        )

    def _export_sample(self, module: torch.jit.ScriptModule) -> tuple:
        # one sample and zero states per (env, joint); the layer count and hidden size come from the weights, which
        # a traced module keeps while it drops the LSTM's attributes
        batch = self._num_envs * self.num_joints
        weights = module.lstm.state_dict()
        state = torch.zeros(len(weights) // 4, batch, weights["weight_hh_l0"].shape[1], device=self._device)
        return torch.zeros(batch, 1, 2, device=self._device), (state, state)

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None, env_mask: wp.array | None = None) -> None:
        # reset the hidden and cell states for the specified environments
        if env_mask is not None:
            for state in self._states_per_env:
                wp.launch(
                    make_masked_fill(state.dtype, 3),
                    dim=state.shape,
                    inputs=[0.0, None, env_mask, state],
                    device=self._device,
                )
        else:
            for state in (self.sea_hidden_state_per_env, self.sea_cell_state_per_env):
                index_fill_(state, env_ids, 0.0, dim=1)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # write the network input
        wp.launch(
            write_lstm_input,
            dim=(self._num_envs, self.num_joints),
            inputs=[wp.from_torch(control_action.joint_positions), wp.from_torch(joint_pos), wp.from_torch(joint_vel)],
            outputs=[self._network_input],
            device=self._device,
        )
        # run network inference; its new states are the ones the next step reads
        outputs = self.network(self._network_inputs)
        wp.copy(self._hidden_state, outputs["h1"])
        wp.copy(self._cell_state, outputs["c1"])
        # clip the torque based on the motor limits
        return self._apply_torque(control_action, outputs["torque"], joint_vel, 1.0)


class ActuatorNetMLP(ActuatorNetBase):
    """Actuator model based on multi-layer perceptron and joint history.

    Many times the analytical model is not sufficient to capture the actuator dynamics, the
    delay in the actuator response, or the non-linearities in the actuator. In these cases,
    a neural network model can be used to approximate the actuator dynamics. This model is
    trained using data collected from the physical actuator and maps the joint state and the
    desired joint command to the produced torque by the actuator.

    This class implements the learned model as a neural network based on the work from
    :cite:t:`hwangbo2019learning`. The class stores the history of the joint positions errors
    and velocities which are used to provide input to the neural network. The model is loaded
    from an ONNX file, or from a TorchScript file exported to ONNX, and runs with Warp-NN.

    Note:
        Only the desired joint positions are used as inputs to the network.

    """

    cfg: ActuatorNetMLPCfg
    """The configuration of the actuator model."""

    def __init__(self, cfg: ActuatorNetMLPCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)

        history_length = max(self.cfg.input_idx) + 1
        if min(self.cfg.input_idx) < -history_length:
            raise IndexError(f"MLP actuator history indices must be at least {-history_length}.")
        if self.cfg.input_order not in ("pos_vel", "vel_pos"):
            raise ValueError(
                f"Invalid input order for MLP actuator net: {self.cfg.input_order}. Must be 'pos_vel' or 'vel_pos'."
            )
        # the history samples the network reads; negative indices count back from the oldest sample
        indices = tuple(index % history_length for index in self.cfg.input_idx)
        input_shape = (self._num_envs * self.num_joints, 2 * len(indices))

        # load the network as an ONNX model and run it with Warp-NN, so that a CUDA graph can record the inference
        self.network = self._load_network(["input"], ["torque"])
        # one input and one output, whatever an ONNX file names them
        if len(self.network.inputs) != 1 or len(self.network.outputs) != 1:
            raise ValueError(
                f"The MLP network in '{cfg.network_file}' must take one input and return one output; it takes"
                f" {len(self.network.inputs)} and returns {len(self.network.outputs)}."
            )
        self._network_input_name = self.network.inputs[0].name
        self._network_output_name = self.network.outputs[0].name

        # create buffers for MLP history, newest sample first
        history_shape = (self._num_envs, history_length, self.num_joints)
        self._joint_pos_error_history = wp.zeros(history_shape, dtype=wp.float32, device=self._device)
        self._joint_vel_history = wp.zeros(history_shape, dtype=wp.float32, device=self._device)
        self._history_indices = wp.array(indices, dtype=wp.int32, device=self._device)
        # the network input, one row per (env, joint)
        self._network_input = wp.zeros(input_shape, dtype=wp.float32, device=self._device)
        # run the network once: Warp-NN allocates its outputs and loads its kernels, which a CUDA graph cannot record
        self.network.prepare({self._network_input_name: self._network_input})

    def _export_sample(self, module: torch.jit.ScriptModule) -> tuple:
        # one input row per (env, joint): the position errors and velocities of the history samples it reads
        return (torch.zeros(self._num_envs * self.num_joints, 2 * len(self.cfg.input_idx), device=self._device),)

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | slice | None = None, env_mask: wp.array | None = None) -> None:
        # reset the history for the specified environments
        for history in (self._joint_pos_error_history, self._joint_vel_history):
            if env_mask is not None:
                wp.launch(
                    make_masked_fill(history.dtype, 3),
                    dim=history.shape,
                    inputs=[0.0, env_mask, None, history],
                    device=self._device,
                )
            else:
                index_fill_(wp.to_torch(history), env_ids, 0.0)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        # move history queue by 1, update top of history and write the scaled network input
        wp.launch(
            update_mlp_history,
            dim=(self._num_envs, self.num_joints),
            inputs=[
                wp.from_torch(control_action.joint_positions),
                wp.from_torch(joint_pos),
                wp.from_torch(joint_vel),
                self._history_indices,
                self.cfg.pos_scale,
                self.cfg.vel_scale,
                self.cfg.input_order == "pos_vel",
            ],
            outputs=[self._joint_pos_error_history, self._joint_vel_history, self._network_input],
            device=self._device,
        )
        # run network inference
        torque = self.network({self._network_input_name: self._network_input})[self._network_output_name]
        # scale the torque and clip it based on the motor limits
        return self._apply_torque(control_action, torque, joint_vel, self.cfg.torque_scale)
