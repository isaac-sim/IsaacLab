# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A frozen foveated DINOv3 that turns a foveated camera's image into patch tokens.

The encoder comes from the ``fovi`` library's model extra (``fovi[models]``) and its weights from Hugging Face, which
the first use downloads.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg

    from ..sensors import FoveatedCameraCfg

FOVI_DINOV3_CHECKPOINT = "fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k"
"""Hugging Face repository of the omni-foveated DINOv3 ViT-S+: fine-tuned on warped-Cartesian retinal images of
128 x 128 samples at many degrees of foveation."""

FOVI_DINOV3_REVISION = "086795d40fe1c1ef8ecb973946f057183d537ec8"
"""Commit of :data:`FOVI_DINOV3_CHECKPOINT` the term loads by default."""

ENCODER_BATCH = 1024
"""Images encoded at a time."""

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class fovi_dinov3_tokens(ManagerTermBase):
    """A foveated camera's RGB image as the patch tokens of a frozen foveated DINOv3.

    The encoder runs once per observation, without gradients, in half precision on CUDA devices. It is part of the
    environment, so a policy trains on its tokens and no gradient reaches it. A retina of 128 x 128 samples gives
    8 x 8 patches of 16 samples a side; the term returns their tokens as a feature map of shape
    (num_envs, features, patches, patches), which a policy reads as it would an image with ``features`` channels.

    Args:
        sensor_cfg: The foveated camera. Its retina must have the resolution and style the encoder was trained on,
            without pooling.
        exit_block: The last transformer block the encoder runs, counted from 1; ``None`` runs them all. See
            :func:`load_fovi_dinov3`.
        checkpoint: Hugging Face repository of the encoder.
        revision: Commit of the repository.
    """

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self.camera = env.scene.sensors[params["sensor_cfg"].name]
        self.encoder, self.patches = load_fovi_dinov3(
            self.camera.cfg,
            env.device,
            params.get("exit_block"),
            params.get("checkpoint", FOVI_DINOV3_CHECKPOINT),
            params.get("revision", FOVI_DINOV3_REVISION),
        )

    @torch.no_grad()
    def __call__(
        self,
        env: ManagerBasedEnv,
        sensor_cfg: SceneEntityCfg,
        exit_block: int | None = None,
        checkpoint: str = FOVI_DINOV3_CHECKPOINT,
        revision: str = FOVI_DINOV3_REVISION,
    ) -> torch.Tensor:
        rgb = self.camera.data.output["rgb"].torch[..., :3]
        maps = []
        for chunk in rgb.split(ENCODER_BATCH):
            image = encoder_input(chunk)
            with torch.autocast(device_type=image.device.type, enabled=image.is_cuda, dtype=torch.bfloat16):
                tokens = self.encoder(image)
            maps.append(tokens.float().transpose(1, 2).reshape(len(chunk), -1, self.patches, self.patches))
        return torch.cat(maps)


def load_fovi_dinov3(
    retina: FoveatedCameraCfg,
    device: str | torch.device,
    exit_block: int | None = None,
    checkpoint: str = FOVI_DINOV3_CHECKPOINT,
    revision: str = FOVI_DINOV3_REVISION,
) -> tuple[torch.nn.Module, int]:
    """Load a frozen foveated DINOv3 for a retina.

    The encoder can stop early. It then holds its first ``exit_block`` transformer blocks only, and its patch tokens
    are those the last of them puts out. The layer norm that follows the encoder's last block is fitted to that
    block's tokens, so it is applied only when the encoder runs to its end.

    Args:
        retina: Configuration of the foveated camera whose image the encoder reads.
        device: Device for the encoder.
        exit_block: The last transformer block the encoder runs, counted from 1. ``None`` runs them all.
        checkpoint: Hugging Face repository of the encoder.
        revision: Commit of the repository.

    Returns:
        The encoder, which maps normalised images to patch tokens of shape (batch, patches * patches, features), and
        the number of patches across the image.

    Raises:
        ValueError: The retina is not what the encoder was trained on, or the encoder has no block ``exit_block``.
    """
    from fovi.models.dinov3 import _get_dinov3_layers, build_fovi_dinov3
    from fovi.models.loading import load_config
    from huggingface_hub import snapshot_download
    from omegaconf import open_dict

    folder = Path(snapshot_download(checkpoint, revision=revision))
    model_cfg, weights, key = load_config(folder.name, True, folder.parent, device="cpu")
    if (retina.foveated_res, retina.foveated_style) != (model_cfg.saccades.resize_size, model_cfg.saccades.mode):
        raise ValueError(
            f"The encoder was trained on {model_cfg.saccades.mode} retinas of {model_cfg.saccades.resize_size}"
            f" samples a side, not {retina.foveated_style} of {retina.foveated_res}."
        )
    if retina.pool_enabled:
        raise ValueError("The encoder reads the retina's samples as they are: set pool_enabled=False on the camera.")
    with open_dict(model_cfg):
        model_cfg.pretrained_model.path = str(folder / "backbone")
        # The fine-tuned weights loaded below replace every weight of the base model.
        model_cfg.pretrained_model.load_weights = False
        model_cfg.model.output_mode = "patch_tokens"
    encoder = build_fovi_dinov3(model_cfg, device=device)
    prefix = "network.backbone."
    state = {name[len(prefix) :]: value for name, value in weights[key].items() if name.startswith(prefix)}
    encoder.load_state_dict(state, strict=True)
    blocks = _get_dinov3_layers(encoder)
    if exit_block is not None and not 1 <= exit_block <= len(blocks):
        raise ValueError(f"The encoder has {len(blocks)} blocks: it cannot stop after block {exit_block}.")
    if exit_block is not None and exit_block < len(blocks):
        # The blocks after the exit are dropped, so they take neither time nor memory.
        del blocks[exit_block:]
        encoder.norm = torch.nn.Identity()
    encoder.requires_grad_(False).eval()
    return encoder, retina.foveated_res // model_cfg.model.vit.patch_size


def encoder_input(rgb: torch.Tensor) -> torch.Tensor:
    """A camera's RGB image, shape (batch, height, width, 3), as the encoder takes it: channels first, normalised
    with ImageNet's mean and standard deviation."""
    image = rgb.permute(0, 3, 1, 2).float()
    if rgb.dtype == torch.uint8:
        image = image / 255.0
    mean = torch.tensor(IMAGENET_MEAN, device=rgb.device)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, device=rgb.device)[None, :, None, None]
    return (image - mean) / std
