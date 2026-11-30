# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ONNX I/O utilities."""

import io
from collections.abc import Callable

import torch

from ..assets import read_file


def load_onnx_model(
    model_path: str,
    sample_inputs: tuple | Callable[[torch.jit.ScriptModule], tuple],
    *,
    device: str,
    input_names: list[str],
    output_names: list[str],
) -> io.BytesIO:
    """Load a network file as an ONNX model.

    An ``.onnx`` file is read as it is. Any other file is loaded as a TorchScript module and exported to ONNX in
    memory, with the TorchScript exporter since the dynamo exporter does not accept TorchScript modules.

    Args:
        model_path: Path to the network file, local or on the Nucleus server.
        sample_inputs: Inputs that trace the TorchScript module for the export, on ``device``, or a function that
            returns them from the loaded module. The exported model takes inputs of their shapes.
        device: Device to load the TorchScript module on.
        input_names: Names of the exported model's inputs.
        output_names: Names of the exported model's outputs.

    Returns:
        The ONNX model. An ``.onnx`` file keeps its own input and output names.
    """
    file_bytes = read_file(model_path)
    if model_path.endswith(".onnx"):
        return file_bytes
    module = torch.jit.load(file_bytes, map_location=device).eval()
    model = io.BytesIO()
    torch.onnx.export(
        module,
        sample_inputs(module) if callable(sample_inputs) else sample_inputs,
        model,
        input_names=input_names,
        output_names=output_names,
        dynamo=False,
    )
    model.seek(0)
    return model
