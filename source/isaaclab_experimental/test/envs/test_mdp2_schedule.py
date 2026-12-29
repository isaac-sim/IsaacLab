# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for sensors that refresh at their own rates inside the captured steps of an MDP2 environment."""

import pytest
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnv
from isaaclab_experimental.envs.mdp2_schedule import SensorSchedule, interval_steps
from isaaclab_newton.renderers import NewtonWarpRendererCfg
from isaaclab_newton.sensors import NewtonRaycastSensorCfg
from test_mdp2_env import cartpole_cfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import CameraCfg, patterns
from isaaclab.sensors.kernels import update_outdated_envs_kernel, update_timestamp_kernel


def test_schedule_repeats_after_the_common_multiple_and_ends_intervals_on_refreshes():
    schedule = SensorSchedule(4, {"every": 1, "step": 4, "slow": 6})
    assert schedule.num_phases == 3
    due = {
        name: [4 * phase + step + 1 for phase in range(3) for step in range(4) if schedule.is_due(name, phase, step)]
        for name in schedule.intervals
    }
    assert due == {"every": list(range(1, 13)), "step": [4, 8, 12], "slow": [6, 12]}
    with pytest.raises(ValueError, match="only every 97 control steps"):
        SensorSchedule(4, {"coprime": 97})


@pytest.mark.parametrize("dt, period", [(0.005, 0.02), (0.005, 0.0333), (1 / 120, 1 / 30), (0.005, 0.0)])
def test_intervals_are_those_of_the_sensors_own_clocks(dt, period):
    outdated = wp.zeros(1, dtype=wp.bool, device="cpu")
    stamps = [wp.zeros(1, dtype=wp.float32, device="cpu") for _ in range(2)]
    elapsed = wp.zeros(1, dtype=wp.float64, device="cpu")
    clocks = [outdated, *stamps, elapsed]
    refreshes = []
    for step in range(1, 200):
        wp.launch(update_timestamp_kernel, 1, inputs=[*clocks, dt, period - 1e-6], device="cpu")
        if outdated.numpy()[0]:
            refreshes.append(step)
        wp.launch(update_outdated_envs_kernel, 1, inputs=clocks, device="cpu")
    interval = interval_steps(period, dt)
    assert refreshes == list(range(interval, 200, interval))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Newton needs a GPU")
@pytest.mark.parametrize("reset_capturable", [True, False])
def test_sensors_slower_than_the_control_step_hold_between_refreshes_and_restart_with_episodes(reset_capturable):
    """A camera that renders every third control step and a scanner that refreshes every second one repeat every six,
    each captured as one graph, or as two around a scene reset that cannot be captured. Between refreshes, only the
    worlds that start an episode see new data."""
    cfg = cartpole_cfg()
    step_dt = cfg.sim.dt * cfg.decimation
    # The camera and the scanner move with the cart, over a floor that the rays hit.
    cfg.scene.floor = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Floor",
        spawn=sim_utils.CuboidCfg(
            size=(3.0, 3.0, 0.1), rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(), mass_props=sim_utils.MassCfg(mass=1.0)
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -3.0)),
    )
    cfg.scene.scanner = NewtonRaycastSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/cart",
        update_period=2 * step_dt,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[0.1, 0.1]),
    )
    cfg.scene.camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/cart/Camera",
        update_period=3 * step_dt,
        # Looking down.
        offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, -0.5), rot=(0.0, 0.7071, 0.0, 0.7071), convention="world"),
        data_types=["depth"],
        width=32,
        height=32,
        spawn=sim_utils.PinholeCameraCfg(focal_length=2.0, horizontal_aperture=4.0, clipping_range=(0.01, 20.0)),
        renderer_cfg=NewtonWarpRendererCfg(),
        update_latest_camera_pose=True,
    )
    depth = mdp2.Term(torch=lambda image: image.flatten(1).nan_to_num(posinf=20.0), shape=("worlds", 32 * 32))
    scan = mdp2.Term(torch=lambda pos_w: pos_w.clone(), shape=("worlds", 3))
    camera, scanner = mdp2.Entity("camera"), mdp2.Entity("scanner")
    cfg.task.observations["depth"] = {"depth": mdp2.Observation(depth, inputs={"image": camera.depth})}
    cfg.task.observations["scan"] = {"scan": mdp2.Observation(scan, inputs={"pos_w": scanner.pos_w})}
    # Replays of every phase compute what uncaptured steps do.
    cfg.verify_capture = 20
    env = MDP2RLEnv(cfg)
    try:
        cart = env.scene["robot"].body_names.index("cart")
        if not reset_capturable:
            env._reset_capturable = False
            env._work = [env._step_work(phase) for phase in range(env._num_phases)]
        env.reset()
        held = {name: value.clone() for name, value in env.observations.items()}
        starts_while_held = {"depth": 0, "scan": 0}
        for step in range(1, 100):
            env.step(torch.ones(env.num_envs, 1, device=env.device))
            # The cameras render after the resets, the scanner refreshes after the first physics of the new episode.
            starting = {"depth": env.episode_length_buf == 0, "scan": env.episode_length_buf == 1}
            for name, every in (("depth", 3), ("scan", 2)):
                changed = (env.observations[name] != held[name]).any(dim=1)
                if step % every == 0:
                    assert changed[~starting[name]].any()
                else:
                    assert not changed[~starting[name]].any()
                    assert changed[starting[name]].all()
                    starts_while_held[name] += int(starting[name].sum())
                held[name] = env.observations[name].clone()
            if step % 2 == 0:
                # The refresh is of the end of the control step, not of its first physics step.
                running = env.episode_length_buf > 0
                pos = env.scene["robot"].data.body_link_pose_w.torch[:, cart, :3]
                torch.testing.assert_close(held["scan"][running], pos[running], atol=1e-5, rtol=0.0)
        assert min(starts_while_held.values()) > 0
        assert (
            env.is_captured
            and env.num_graphs == (1 if reset_capturable else 2)
            and env.scene_data.schedule.num_phases == 6
        )
    finally:
        env.close()
