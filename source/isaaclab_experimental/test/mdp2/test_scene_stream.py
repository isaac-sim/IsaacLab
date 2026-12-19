# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The reserved ``scene`` random stream: per-world keys that seed a simulator's own randomness at reset."""

import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import rng
from isaaclab_experimental.mdp2.plan import Call
from test_mdp2 import DEVICE, PointMassScene, make_builder

from isaaclab.utils.warp import ProxyArray


def mask(*values: bool) -> ProxyArray:
    return ProxyArray(wp.from_torch(torch.tensor(values, device=DEVICE)))


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_scene_stream_always_present(backend):
    scene = PointMassScene(num_worlds=3, device=DEVICE)
    mdp = make_builder(scene.schema).finalize(device=DEVICE, backend=backend)
    assert "scene" in mdp.streams
    assert mdp2.scene_keys(mdp, mdp.state(scene)).torch.shape == (3,)


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_other_streams_unchanged(backend):
    """A stream's values depend only on its name, the seed, and the world, so adding ``scene`` changes no other."""
    scene = PointMassScene(num_worlds=3, device=DEVICE)
    mdp = make_builder(scene.schema, random=True).finalize(device=DEVICE, backend=backend)
    state = mdp.state(scene, seed=5)
    others = [name for name in mdp.streams if name != "scene"]
    assert others, "the random task has streams of its own"
    for name in others:
        alone = rng.streams(5, (name,), 3, DEVICE)[0]
        assert torch.equal(state.rng.torch[mdp.streams.index(name)], alone), name


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_scene_keys_follow_episode_streams(backend):
    """With episode streams, episode k's scene key is the same in whichever world, and at any number of worlds."""
    keys = []
    for num_worlds, reset in ((4, (True, False, False, True)), (5, (False, True, False, False, False))):
        scene = PointMassScene(num_worlds=num_worlds, device=DEVICE)
        mdp = make_builder(scene.schema).finalize(device=DEVICE, backend=backend, episode_streams=True)
        state = mdp.state(scene, seed=7)
        mdp2.reset(mdp, state, mask(*reset))
        keys.append(mdp2.scene_keys(mdp, state).torch.clone())
    # Episode 0 runs in world 0 of the first MDP and in world 1 of the second.
    assert keys[0][0] == keys[1][1]
    # Episode 1 (world 3 of the first) differs from episode 0.
    assert keys[0][3] != keys[0][0]


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_begin_reset_then_reset_equals_reset(backend):
    states = []
    for split in (False, True):
        scene = PointMassScene(num_worlds=4, device=DEVICE)
        mdp = make_builder(scene.schema, random=True).finalize(device=DEVICE, backend=backend)
        state = mdp.state(scene, seed=3)
        m = mask(True, False, True, True)
        if split:
            mdp2.begin_reset(mdp, state, m)
            for launch in mdp.launches.reset:
                launch(Call(state, mask=m))
        else:
            mdp2.reset(mdp, state, m)
        states.append(state.rng.torch.clone())
    assert torch.equal(*states)
