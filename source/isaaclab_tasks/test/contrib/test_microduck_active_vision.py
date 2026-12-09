# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The policy model, the sampling of starts and the walking policy of the MicroDuck active-vision tasks, without a
simulator."""

import itertools

import pytest
import torch
from tensordict import TensorDict

pytest.importorskip("rsl_rl")
pytest.importorskip("isaaclab_fovi", reason="needs the fovi extra")

from rsl_rl.models import MLPModel  # noqa: E402
from rsl_rl.storage import RolloutStorage  # noqa: E402

from isaaclab_tasks.contrib.active_gaze.microduck import search_env_cfg
from isaaclab_tasks.contrib.active_gaze.microduck.active_vision_env_cfg import DISTANCE_EDGES
from isaaclab_tasks.contrib.active_gaze.microduck.agents import BoundedGaussianDistributionCfg
from isaaclab_tasks.contrib.active_gaze.microduck.mdp.actions import WalkerPolicy
from isaaclab_tasks.contrib.active_gaze.microduck.mdp.events import draw_reset_bank
from isaaclab_tasks.contrib.active_gaze.microduck.models import TargetCuedModel
from isaaclab_tasks.contrib.active_gaze.microduck.sampling import SuccessGuidedSampler

ENVS, STEPS, ACTIONS = 6, 5, 5
KINDS, TOKEN, MAP, WIDTH = 4, 12, 3, 8
READOUT = {"width": WIDTH, "heads": 2, "free_queries": 2}
GROUPS = {"actor": ["policy", "instruction", "retina"]}


def _observations(generator: torch.Generator) -> TensorDict:
    kinds = torch.randint(KINDS, (ENVS,), generator=generator)
    return TensorDict(
        {
            "policy": torch.randn(ENVS, 7, generator=generator),
            "instruction": torch.nn.functional.one_hot(kinds, KINDS).float(),
            # Tokens far from unit scale, each feature about its own offset.
            "retina": 5.0 * torch.randn(ENVS, TOKEN, MAP, MAP, generator=generator)
            + 20.0 * torch.arange(TOKEN)[None, :, None, None],
        },
        batch_size=[ENVS],
    )


def _model(generator: torch.Generator, **kwargs) -> TargetCuedModel:
    torch.manual_seed(0)
    return TargetCuedModel(
        _observations(generator), GROUPS, "actor", ACTIONS, hidden_dims=[16], readout_cfg=READOUT, **kwargs
    )


def test_the_readout_takes_tokens_of_any_scale_and_leaves_at_unit_scale():
    generator = torch.Generator().manual_seed(0)
    model = _model(generator)
    observations = _observations(generator)

    model.update_normalization(observations)
    with torch.no_grad():
        standardised = model.readout.standardise(observations["retina"].flatten(2).transpose(1, 2))
        seen = model.readout(observations["retina"], observations["instruction"])

    assert standardised.mean().abs() < 0.05 and abs(standardised.std() - 1.0) < 0.05
    by_query = seen.reshape(ENVS, 1 + READOUT["free_queries"], WIDTH)
    torch.testing.assert_close(by_query.mean(dim=-1), torch.zeros(ENVS, 3), atol=1e-5, rtol=0)
    torch.testing.assert_close(by_query.std(dim=-1, unbiased=False), torch.ones(ENVS, 3), atol=1e-3, rtol=0)
    # The memory reads the 1D groups and every query's result; the head reads those and the memory.
    features = 7 + KINDS + 3 * WIDTH
    assert model.rnn.rnn.input_size == features
    assert model.mlp[0].in_features == features + model.rnn_hidden_dim


def test_the_instruction_changes_what_the_cued_query_reads_and_nothing_else():
    generator = torch.Generator().manual_seed(0)
    readout = _model(generator).readout.eval()
    tokens = _observations(generator)["retina"]
    first = torch.nn.functional.one_hot(torch.zeros(ENVS, dtype=torch.long), KINDS).float()
    second = torch.nn.functional.one_hot(torch.ones(ENVS, dtype=torch.long), KINDS).float()

    with torch.no_grad():
        for_first, for_second = readout(tokens, first), readout(tokens, second)

    assert not torch.allclose(for_first[:, :WIDTH], for_second[:, :WIDTH], atol=1e-3)
    torch.testing.assert_close(for_first[:, WIDTH:], for_second[:, WIDTH:])


def test_an_update_reproduces_the_rollout():
    """Padded trajectories with their saved states give, step for step, what the rollout gave."""
    generator = torch.Generator().manual_seed(1)
    model = _model(generator).eval()
    storage = RolloutStorage("rl", ENVS, STEPS, _observations(generator), [ACTIONS])
    dones = torch.zeros(STEPS, ENVS)
    dones[1, 0] = dones[2, 3] = dones[3, 3] = dones[0, 5] = 1.0
    with torch.no_grad():
        for step in range(STEPS):
            transition = RolloutStorage.Transition()
            transition.observations = _observations(generator)
            transition.hidden_states = (model.get_hidden_state(), None)
            transition.actions = model(transition.observations)
            transition.rewards = torch.zeros(ENVS)
            transition.dones = dones[step]
            transition.values = torch.zeros(ENVS, 1)
            transition.actions_log_prob = torch.zeros(ENVS)
            transition.distribution_params = (transition.actions,)
            storage.add_transition(transition)
            model.reset(dones[step])

        batches = 0
        for batch in storage.recurrent_mini_batch_generator(num_mini_batches=2, num_epochs=1):
            updated = model(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0])
            # The storage hands back the rollout's own outputs as the batch's actions.
            torch.testing.assert_close(updated, batch.actions, atol=1e-5, rtol=1e-5)
            batches += 1
    assert batches == 2


def test_bounded_noise_comes_back_inside_its_bounds_and_can_still_shrink():
    generator = torch.Generator().manual_seed(2)
    bounds = BoundedGaussianDistributionCfg()
    model = _model(generator, distribution_cfg=bounds.to_dict())
    observations = _observations(generator)
    with torch.no_grad():
        model.distribution.std_param.fill_(7.0)

    model(observations, stochastic_output=True)
    torch.testing.assert_close(model.distribution.std_param.detach(), torch.full((ACTIONS,), bounds.max_std))

    # At the bound the deviation still has a gradient, so less noise can be learned.
    model(observations, stochastic_output=True)
    model.distribution.std.sum().backward()
    assert (model.distribution.std_param.grad != 0).all()


def _with_rates(rates: list[float], **settings) -> SuccessGuidedSampler:
    """A sampler whose bins have had 100 episodes each, with the given success rates."""
    sampler = SuccessGuidedSampler(len(rates), **settings)
    for index, rate in enumerate(rates):
        succeeded = torch.arange(100) < round(100 * rate)
        sampler.update(torch.full((100,), index), succeeded)
    return sampler


def test_a_start_is_drawn_the_more_often_the_nearer_its_success_is_to_the_target():
    torch.testing.assert_close(SuccessGuidedSampler(8).probabilities(), torch.full((8,), 1 / 8))

    sampler = _with_rates([0.0, 0.25, 0.5, 0.75, 1.0])
    torch.testing.assert_close(sampler.rates, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    probabilities = sampler.probabilities()
    assert probabilities.argmax() == 2
    assert probabilities[1] == pytest.approx(probabilities[3].item(), rel=1e-4)
    # A bin that is never or always solved stays in the draw, well below the others.
    assert 0.0 < probabilities[0] < probabilities[1] / 3 and 0.0 < probabilities[4] < probabilities[3] / 3
    assert probabilities.sum() == pytest.approx(1.0)

    # The target rate moves the bins that are drawn most, and no concentration is a uniform draw.
    assert _with_rates([0.1, 0.5, 0.9], target=0.8).probabilities().argmax() == 2
    assert _with_rates([0.1, 0.5, 0.9], target=0.2).probabilities().argmax() == 0
    uniform = _with_rates([0.0, 0.5, 1.0], concentration=0.0).probabilities()
    torch.testing.assert_close(uniform, torch.full((3,), 1 / 3))

    torch.manual_seed(0)
    sampler = _with_rates([0.0, 0.5, 1.0, 0.5])
    drawn = torch.bincount(sampler.sample(20000), minlength=4) / 20000
    torch.testing.assert_close(drawn, sampler.probabilities(), atol=0.02, rtol=0.0)


def test_a_success_rate_is_over_a_bins_last_episodes():
    sampler = SuccessGuidedSampler(3, history=4)

    # Six episodes end in bin 1 at once: its ring keeps the last four. Bin 2 has had two episodes.
    bins = torch.tensor([1, 2, 1, 1, 1, 2, 1, 1])
    succeeded = torch.tensor([True, True, True, False, False, False, True, True])
    sampler.update(bins, succeeded)

    assert sampler.episodes.tolist() == [0, 6, 2]
    assert sampler.counts.tolist() == [0, 4, 2]
    assert sampler.rates.tolist() == [0.0, 0.5, 0.5]
    # Later episodes push the oldest out.
    sampler.update(torch.tensor([1, 1]), torch.tensor([True, True]))
    assert sampler.rates.tolist() == [0.0, 1.0, 0.5]


def test_every_start_of_the_search_bank_is_what_its_reset_state_says():
    params = search_env_cfg.MicroDuckHouseholdSearchEnvCfg().events.objects.params
    names = ("distance_edges", "eccentricity_edges_deg", "floor", "robot_margin", "object_margin")
    names += ("min_separation", "start_clearance", "bank_seed")
    objects, rows = 16, 48
    robots, layouts = draw_reset_bank(rows, objects, *(params[name] for name in names))
    (x_low, x_high), (y_low, y_high) = params["floor"]
    distances, eccentricities = len(params["distance_edges"]) - 1, len(params["eccentricity_edges_deg"]) - 1
    assert tuple(params["distance_edges"]) == tuple(DISTANCE_EDGES)
    assert robots.shape == (distances * eccentricities, rows, 3)
    assert layouts.shape == (distances * eccentricities, rows, objects, 2)

    offset = layouts[:, :, 0] - robots[..., :2]
    distance = offset.norm(dim=-1).reshape(distances, eccentricities, rows)
    bearing = torch.atan2(offset[..., 1], offset[..., 0]) - robots[..., 2]
    bearing = torch.atan2(bearing.sin(), bearing.cos())
    eccentricity = bearing.abs().rad2deg().reshape(distances, eccentricities, rows)
    for index, (near, far) in enumerate(itertools.pairwise(params["distance_edges"])):
        assert distance[index].amin() >= near - 1e-4 and distance[index].amax() <= far + 1e-4
    for index, (inner, outer) in enumerate(itertools.pairwise(params["eccentricity_edges_deg"])):
        assert eccentricity[:, index].amin() >= inner - 1e-3 and eccentricity[:, index].amax() <= outer + 1e-3
    # The object a start is set about stands to either side of the heading.
    assert 0.3 < (bearing > 0).float().mean() < 0.7

    gaps = (layouts[..., :, None, :] - layouts[..., None, :, :]).norm(dim=-1) + torch.eye(objects) * 1e6
    assert gaps.amin() >= params["min_separation"]
    assert (layouts[:, :, 1:] - robots[:, :, None, :2]).norm(dim=-1).amin() >= params["start_clearance"]
    assert layouts[..., 0].amin() >= x_low + params["object_margin"]
    assert layouts[..., 0].amax() <= x_high - params["object_margin"]
    assert layouts[..., 1].amin() >= y_low + params["object_margin"]
    assert layouts[..., 1].amax() <= y_high - params["object_margin"]
    assert robots[..., 0].amin() >= x_low + params["robot_margin"]
    assert robots[..., 0].amax() <= x_high - params["robot_margin"]
    assert robots[..., 1].amin() >= y_low + params["robot_margin"]
    assert robots[..., 1].amax() <= y_high - params["robot_margin"]
    # A robot that starts where it may does not start where its episode would end.
    assert params["robot_margin"] > search_env_cfg.WALL_MARGIN

    # The bank is the same for the same seed.
    again_robots, again_layouts = draw_reset_bank(rows, objects, *(params[name] for name in names))
    assert torch.equal(robots, again_robots) and torch.equal(layouts, again_layouts)


def test_the_walker_policy_computes_what_rsl_rls_actor_computes():
    """The walking policy is rebuilt from a checkpoint's actor weights alone, without RSL-RL's model."""
    torch.manual_seed(0)
    observations = TensorDict({"policy": 3.0 * torch.randn(64, 5) + 1.0}, batch_size=[64])
    actor = MLPModel(
        observations, {"actor": ["policy"]}, "actor", 3, hidden_dims=[8, 4], activation="elu", obs_normalization=True
    )
    actor.update_normalization(observations)
    actor.eval()

    walker = WalkerPolicy(actor.state_dict())

    with torch.no_grad():
        torch.testing.assert_close(walker(observations["policy"]), actor(observations))
