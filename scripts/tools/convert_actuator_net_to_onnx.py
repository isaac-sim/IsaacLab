# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Convert a TorchScript actuator network to the ONNX model that the Isaac Lab network actuators load.

:class:`~isaaclab.actuators.ActuatorNetLSTM` and :class:`~isaaclab.actuators.ActuatorNetMLP` run their networks with
Warp-NN from an ONNX model. A TorchScript ``network_file`` is exported to ONNX each time the actuator loads; this script
exports it once, with a batch dimension of any size, so that ``network_file`` can point to the ``.onnx`` file instead.
The script then runs the ONNX model with Warp-NN and compares it with the TorchScript module, so a network that uses an
operator Warp-NN does not support fails here.

Examples:

.. code-block:: bash

    ./isaaclab.sh -p scripts/tools/convert_actuator_net_to_onnx.py lstm anydrive_3_lstm_jit.pt anydrive_3_lstm.onnx
    ./isaaclab.sh -p scripts/tools/convert_actuator_net_to_onnx.py mlp unitree_go1.pt unitree_go1.onnx

"""

import argparse
import io

import torch
import warp as wp
from warp_nn.runtime import OnnxRuntime

from isaaclab.utils.assets import read_file
from isaaclab.utils.io import export_torchscript_to_onnx

# Names the actuators look up; the LSTM states put their batch second, after the layers.
NAMES = {
    "lstm": (["input", "h0", "c0"], ["torque", "h1", "c1"]),
    "mlp": (["input"], ["torque"]),
}


def sample_inputs(kind: str, batch: int):
    """Return a function that builds zero inputs of ``batch`` rows for a loaded TorchScript network."""

    def build(module: torch.jit.ScriptModule) -> tuple:
        if kind == "lstm":
            weights = module.lstm.state_dict()
            state = torch.zeros(len(weights) // 4, batch, weights["weight_hh_l0"].shape[1])
            return torch.zeros(batch, 1, 2), (state, state)
        # the first weight matrix is the first layer's, whose columns are the input features
        num_features = next(value for value in module.state_dict().values() if value.ndim == 2).shape[1]
        return (torch.zeros(batch, num_features),)

    return build


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kind", choices=sorted(NAMES), help="Network type: the actuator that loads it.")
    parser.add_argument("checkpoint", help="TorchScript network file, local or on the Nucleus server.")
    parser.add_argument("output", help="Path of the ONNX model to write.")
    args = parser.parse_args()

    input_names, output_names = NAMES[args.kind]
    batch_axes = {name: {1 if name[0] in "hc" else 0: "batch"} for name in input_names + output_names}
    model = export_torchscript_to_onnx(
        args.checkpoint,
        sample_inputs(args.kind, batch=2),
        device="cpu",
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=batch_axes,
    )
    with open(args.output, "wb") as file:
        file.write(model.getvalue())

    # run the model with Warp-NN at another batch size and compare it with the TorchScript module
    module = torch.jit.load(read_file(args.checkpoint), map_location="cpu").eval()
    sample = sample_inputs(args.kind, batch=5)(module)
    flat = [torch.randn_like(x) for x in ((sample[0], *sample[1]) if args.kind == "lstm" else sample)]
    with torch.no_grad():
        result = module(flat[0], (flat[1], flat[2])) if args.kind == "lstm" else module(flat[0])
    expected = (result[0], *result[1]) if args.kind == "lstm" else (result,)
    runtime = OnnxRuntime(io.BytesIO(model.getvalue()), device="cpu")
    outputs = runtime({name: wp.from_torch(x) for name, x in zip(input_names, flat)})
    error = max(
        (wp.to_torch(outputs[name]).reshape(value.shape) - value).abs().max().item()
        for name, value in zip(output_names, expected)
    )
    print(f"Wrote {args.output}; max difference from the TorchScript module at batch 5: {error:.2e}")


if __name__ == "__main__":
    main()
