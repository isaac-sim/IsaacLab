# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""ONNX I/O utilities."""

import io
from collections.abc import Callable

import torch

from ..assets import read_file


def load_onnx_model(model_path: str) -> io.BytesIO:
    """Read an ONNX model file.

    Args:
        model_path: Path to the ``.onnx`` file, local or on the Nucleus server.

    Returns:
        The ONNX model.

    Raises:
        ValueError: If the file is not an ``.onnx`` file.
    """
    if not model_path.endswith(".onnx"):
        raise ValueError(f"Expected an ONNX model file (.onnx), got '{model_path}'.")
    return read_file(model_path)


def export_torchscript_to_onnx(
    model_path: str,
    sample_inputs: Callable[[torch.jit.ScriptModule], tuple],
    *,
    device: str,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> io.BytesIO:
    """Load a TorchScript module and export it to an ONNX model in memory.

    The module is exported with the TorchScript exporter, since the dynamo exporter does not accept TorchScript
    modules.

    Args:
        model_path: Path to the TorchScript file, local or on the Nucleus server.
        sample_inputs: Function that returns, from the loaded module, the inputs that trace it for the export, on
            ``device``. The exported model takes inputs of their shapes, except along ``dynamic_axes``.
        device: Device to load the module on.
        input_names: Names of the exported model's inputs.
        output_names: Names of the exported model's outputs.
        dynamic_axes: Axes of the named inputs and outputs that take any size, as :func:`torch.onnx.export` takes
            them. Defaults to None, in which case every axis keeps the size of the sample inputs.

    Returns:
        The ONNX model.
    """
    module = torch.jit.load(read_file(model_path), map_location=device).eval()
    model = io.BytesIO()
    torch.onnx.export(
        module,
        sample_inputs(module),
        model,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        dynamo=False,
    )
    model.seek(0)
    return model
