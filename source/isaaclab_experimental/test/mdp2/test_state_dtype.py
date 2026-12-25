# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Term state in another precision than float32: float64 accumulators keep increments that float32 loses."""

import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from test_mdp2 import DEVICE, PointMassScene, robot

from isaaclab.utils.warp import ProxyArray

GAIN = 1e-9
STEPS = 1000


@wp.func
def accumulate64_warp(
    world: int, joint_pos: wp.array2d(dtype=float), total: wp.array(dtype=wp.float64), gain: float
) -> float:
    total[world] = total[world] + wp.float64(gain) * wp.float64(joint_pos[world, 0])
    return float(total[world] - wp.float64(1.0))


def accumulate64_torch(joint_pos, total, *, gain):
    total.add_(gain * joint_pos[:, 0].double())
    return (total - 1.0).float()


def accumulate64(checkpoint: bool = False) -> mdp2.Term:
    """Sum of ``gain`` times the first joint position, from 1, in float64."""
    state = mdp2.State(initial=1.0, dtype=wp.float64, checkpoint=checkpoint)
    return mdp2.Term(torch=accumulate64_torch, warp=accumulate64_warp, state={"total": state})


def build(backend: str, checkpoint: bool = False):
    scene = PointMassScene(num_worlds=4, device=DEVICE)
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_quantity(
        "sum", mdp2.Quantity(accumulate64(checkpoint), inputs={"joint_pos": robot.joint_pos}, params={"gain": GAIN})
    )
    mdp = builder.finalize(device=DEVICE, backend=backend)
    state = mdp.state(scene)
    return scene, mdp, state


TOTAL = mdp2.term_state("quantities.sum", "total")


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_float64_state_accumulates(backend):
    scene, mdp, state = build(backend)
    transition = mdp.transition()
    total = state.arrays[TOTAL].torch
    assert total.dtype == torch.float64 and total.tolist() == [1.0] * 4
    scene.data("robot", "joint_pos").torch.fill_(1.0)
    for _ in range(STEPS):
        mdp2.evaluate(mdp, state, transition)
    # The same additions in float64, in order: the state must match them bit for bit. In float32 the state would
    # stay at exactly 1.0, since 1e-9 is below half an ulp of 1.
    gain = torch.tensor(GAIN, dtype=torch.float32).double()
    expected = torch.tensor(1.0, dtype=torch.float64)
    for _ in range(STEPS):
        expected = expected + gain
    assert expected - 1.0 > 0.99e-6
    assert torch.equal(total.cpu(), expected.expand(4))
    torch.testing.assert_close(
        state.arrays[mdp2.quantities.sum].torch,
        torch.full((4,), float(expected - 1.0), device=DEVICE),
        rtol=1e-6,
        atol=0,
    )


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_float64_state_resets_to_initial(backend):
    scene, mdp, state = build(backend)
    transition = mdp.transition()
    scene.data("robot", "joint_pos").torch.fill_(1.0)
    mdp2.evaluate(mdp, state, transition)
    mask = torch.tensor([True, False, True, False], device=DEVICE)
    mdp2.reset(mdp, state, ProxyArray(wp.from_torch(mask)))
    total = state.arrays[TOTAL].torch
    assert total[mask].tolist() == [1.0, 1.0] and (total[~mask] > 1.0).all()


def test_float64_state_checkpoint_roundtrip():
    scene, mdp, state = build("warp", checkpoint=True)
    transition = mdp.transition()
    scene.data("robot", "joint_pos").torch.fill_(1.0)
    mdp2.evaluate(mdp, state, transition)
    saved = mdp2.checkpoint(mdp, state)
    values = next(value for name, value in saved.items() if "total" in name)
    assert values.dtype == torch.float64
    _, mdp_b, state_b = build("warp", checkpoint=True)
    mdp2.restore(mdp_b, state_b, saved)
    assert torch.equal(state_b.arrays[TOTAL].torch, state.arrays[TOTAL].torch)


def test_float64_state_restore_rejects_dtype_mismatch():
    _, mdp, state = build("warp", checkpoint=True)
    saved = {name: value.float() for name, value in mdp2.checkpoint(mdp, state).items()}
    with pytest.raises(ValueError, match="dtype"):
        mdp2.restore(mdp, state, saved)


def test_migrate_keeps_float64_state():
    scene, mdp, state = build("warp")
    transition = mdp.transition()
    scene.data("robot", "joint_pos").torch.fill_(1.0)
    mdp2.evaluate(mdp, state, transition)
    before = state.arrays[TOTAL].torch.clone()
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_quantity(
        "sum", mdp2.Quantity(accumulate64(), inputs={"joint_pos": robot.joint_pos}, params={"gain": GAIN})
    )
    mdp_b = builder.finalize(device=DEVICE, backend="warp")
    state_b = mdp_b.state(scene)
    mdp2.migrate(mdp, state, mdp_b, state_b)
    assert torch.equal(state_b.arrays[TOTAL].torch, before)
