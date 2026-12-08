# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The frozen foveated DINOv3 and its early exit, without a simulator. Downloads the encoder's checkpoint."""

import pytest
import torch
from isaaclab_fovi.mdp import load_fovi_dinov3
from isaaclab_fovi.sensors import FoveatedCameraCfg

pytest.importorskip("fovi.models.dinov3", reason="The encoder needs the fovi[models] extra.")

EXIT = 5
FEATURES = 384


def _retina(**kwargs) -> FoveatedCameraCfg:
    return FoveatedCameraCfg(prim_path="/World/Camera", **{"foveated_res": 128, **kwargs})


def _blocks(encoder: torch.nn.Module) -> list[torch.nn.Module]:
    from fovi.models.dinov3 import _get_dinov3_layers

    return _get_dinov3_layers(encoder)


def test_an_early_exit_gives_the_tokens_of_its_block():
    retina = _retina()
    image = torch.randn(2, 3, 128, 128, generator=torch.Generator().manual_seed(0))
    whole, patches = load_fovi_dinov3(retina, "cpu")
    kept = []
    _blocks(whole)[EXIT - 1].register_forward_hook(
        lambda module, inputs, output: kept.append(output if isinstance(output, torch.Tensor) else output[0])
    )
    early, _ = load_fovi_dinov3(retina, "cpu", exit_block=EXIT)
    last, _ = load_fovi_dinov3(retina, "cpu", exit_block=len(_blocks(whole)))
    with torch.no_grad():
        final = whole(image)
        tokens = early(image)

        assert len(_blocks(early)) == EXIT
        assert tokens.shape == (2, patches * patches, FEATURES)
        # The patch tokens follow the class token and the register tokens.
        torch.testing.assert_close(tokens, kept[0][:, -(patches * patches) :], atol=1e-5, rtol=0)
        # An exit after the last block is the whole encoder, with the layer norm that follows it.
        assert torch.equal(last(image), final)
    assert not any(parameter.requires_grad for parameter in early.parameters())


@pytest.mark.parametrize(
    "retina, exit_block, message",
    [
        (_retina(), 0, "blocks"),
        (_retina(), 13, "blocks"),
        (_retina(foveated_res=64), None, "trained on"),
        (_retina(pool_enabled=True), None, "pool_enabled"),
    ],
)
def test_a_retina_or_exit_the_encoder_cannot_serve_is_rejected(retina, exit_block, message):
    with pytest.raises(ValueError, match=message):
        load_fovi_dinov3(retina, "cpu", exit_block=exit_block)
