# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Per-environment observation fault schedules."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import torch
import warp as wp

from .. import clone, to_dict, validate
from .fault_cfg import FaultModelCfg


@wp.kernel(enable_backward=False)
def _reset_schedules(
    seed: int,
    ids: wp.array(dtype=int),
    bounds: wp.array2d(dtype=int),
    episodes: wp.array(dtype=int),
    steps: wp.array(dtype=int),
    onset: wp.array2d(dtype=int),
    duration: wp.array2d(dtype=int),
    captured: wp.array2d(dtype=wp.bool),
):
    env = ids[wp.tid()]
    if env < 0 or env >= episodes.shape[0]:
        return
    steps[env] = 0
    episode = episodes[env] + 1
    episodes[env] = episode
    # Key the stream by identity, independent of reset batch order and the policy's RNG.
    state = wp.rand_init(int(wp.rand_init(seed, env)), episode)
    for i in range(bounds.shape[0]):
        onset[env, i] = wp.randi(state, bounds[i, 0], bounds[i, 1] + 1)
        duration[env, i] = wp.randi(state, bounds[i, 2], bounds[i, 3] + 1)
        captured[env, i] = False


class FaultModel:
    """Apply scheduled faults to batched observations without changing the input.

    Call :meth:`reset` at the start of an episode and :meth:`advance` once per control step.
    Reading observations never advances time. Only reset environments draw new schedules.

    Attributes:
        episode_count: Zero-based episode indices, shape [num_envs]. Initially -1.
        onset: First affected steps, shape [num_envs, num_faults].
        duration: Fully affected step counts, shape [num_envs, num_faults]. -1 means persistent.

    Treat these tensors as read-only. Their storage is reused across resets.
    """

    def __init__(self, cfg: FaultModelCfg, num_envs: int, device: str, *, seed: int = 0, log_dir: str | None = None):
        """Initialize the schedule and optional recording.

        Args:
            cfg: Ordered observation faults.
            num_envs: Number of environments.
            device: Device of the observation tensors.
            seed: Seed for episode schedules.
            log_dir: Run directory for JSON Lines records. Recording copies schedules to the host at reset.
        """
        validate(cfg)
        self._faults = clone(cfg).faults
        self._seed = seed
        self._ids = torch.arange(num_envs, dtype=torch.int32, device=device)
        self.episode_count = torch.full_like(self._ids, -1)
        self._steps = torch.zeros_like(self._ids)
        shape = (num_envs, len(cfg.faults))
        self.onset = torch.zeros(shape, dtype=torch.int32, device=device)
        self.duration = torch.zeros_like(self.onset)
        self._enabled = torch.ones(shape, dtype=torch.bool, device=device)
        self._captured = torch.zeros_like(self._enabled)
        self._frozen: dict[int, torch.Tensor] = {}
        bounds = []
        for i, spec in enumerate(cfg.faults):
            if spec.env_ids is not None:
                if any(type(j) is not int or not 0 <= j < num_envs for j in spec.env_ids):
                    raise ValueError(f"Fault env_ids must be indices in [0, {num_envs}).")
                self._enabled[:, i] = False
                self._enabled[spec.env_ids, i] = True
            onset = spec.onset
            duration = -1 if spec.duration is None else spec.duration
            if isinstance(onset, int):
                onset = (onset, onset)
            if isinstance(duration, int):
                duration = (duration, duration)
            bounds.append((*onset, *duration))
        self._bounds = torch.tensor(bounds, dtype=torch.int32, device=device)
        self._recovery = torch.tensor([f.recovery for f in cfg.faults], dtype=torch.int32, device=device)
        self._log_path = None
        if log_dir is not None:
            rank = os.environ.get("RANK")
            suffix = f".{rank}" if rank is not None else ""
            self._log_path = Path(log_dir) / f"observation_faults{suffix}.jsonl"
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._record({"seed": seed, "num_envs": num_envs, "model": to_dict(cfg)})

    @property
    def active(self) -> torch.Tensor:
        """Boolean mask of active and recovering faults, shape [num_envs, num_faults]."""
        age = self._steps[:, None] - self.onset
        return self._enabled & (age >= 0) & ((self.duration < 0) | (age < self.duration + self._recovery))

    def seed(self, seed: int) -> None:
        """Restart the episode sequence before a full environment reset."""
        self._seed = seed
        self.episode_count.fill_(-1)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Start new episodes for the given distinct environment indices, or all by default."""
        ids = self._ids if env_ids is None else torch.as_tensor(env_ids, device=self._ids.device, dtype=torch.int32)
        if not self._faults or not len(ids):
            return
        wp.launch(
            _reset_schedules,
            dim=len(ids),
            inputs=[self._seed, ids, self._bounds],
            outputs=[self.episode_count, self._steps, self.onset, self.duration, self._captured],
            device=str(ids.device),
            stream=wp.stream_from_torch(ids.device) if ids.is_cuda else None,
        )
        if self._log_path is not None:
            # Make one host transfer for the whole reset batch.
            rows = torch.cat(
                (ids[:, None], self.episode_count[ids, None], self.onset[ids], self.duration[ids]), dim=1
            ).cpu()
            split = 2 + len(self._faults)
            self._record(
                {
                    "seed": self._seed,
                    "env_ids": rows[:, 0].tolist(),
                    "episode": rows[:, 1].tolist(),
                    "onset": rows[:, 2:split].tolist(),
                    "duration": rows[:, split:].tolist(),
                }
            )

    def advance(self) -> None:
        """Advance all schedules by one control step, before computing terminal observations."""
        if self._faults:
            self._steps.add_(1)

    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        """Return a faulted floating-point observation of the same shape as the input [num_envs, ...]."""
        if not self._faults:
            return data
        if not isinstance(data, torch.Tensor) or not data.is_floating_point():
            raise TypeError("Observation faults require a floating-point policy tensor.")
        if not data.ndim or data.shape[0] != len(self._ids):
            raise ValueError("The first observation dimension must match num_envs.")
        result = data.clone()
        active = self.active
        mask_shape = (len(self._ids),) + (1,) * (data.ndim - 1)
        for i, spec in enumerate(self._faults):
            live = result
            if spec.index_range is not None:
                start, stop = spec.index_range
                if data.ndim < 2 or stop > data.shape[-1]:
                    raise ValueError(f"Fault index_range {spec.index_range} exceeds observation shape {data.shape}.")
                live = result[..., start:stop]
            age = self._steps - self.onset[:, i]
            duration = self.duration[:, i]
            if spec.kind == "dropout":
                failed = spec.magnitude
            elif spec.kind == "freeze":
                if i not in self._frozen:
                    # A later reset can run outside the rollout's inference context.
                    with torch.inference_mode(False):
                        self._frozen[i] = torch.zeros_like(live)
                held = self._frozen[i]
                capture = active[:, i] & ~self._captured[:, i]
                torch.where(capture.view(mask_shape), live.detach(), held, out=held)
                self._captured[:, i] |= capture
                failed = held
            else:
                count = age + 1 if spec.duration is None else torch.minimum(age + 1, duration)
                failed = live + (count * spec.magnitude).to(live.dtype).view(mask_shape)
            if spec.recovery:
                # The first recovery sample is one increment towards the live reading.
                progress = (age - duration + 1) / (spec.recovery + 1)
                blend = failed + (live - failed) * progress.to(live.dtype).view(mask_shape)
                failed = torch.where((age >= duration).view(mask_shape), blend, failed)
            live.copy_(torch.where(active[:, i].view(mask_shape), failed, live))
        return result

    def _record(self, entry: dict) -> None:
        """Append one configuration or reset batch, including the realized schedule."""
        with self._log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
