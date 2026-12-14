# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Recompose Franka's inspection task during a scripted reach on Newton.

Run ``uv run python scripts/environments/live_mdp2.py --trace reach.jsonl`` for a scripted sequence.
For external control, run with ``--socket /tmp/reach.sock`` instead. In another terminal use
``uv run python scripts/environments/live_mdp2.py --socket /tmp/reach.sock --send add``.
Other commands are score, clear and stop. Use a private directory for your socket on shared machines.
"""

import argparse
import copy
import json
import math
import socket
import time
from pathlib import Path

import warp as wp


@wp.func
def inspection(
    world: int,
    poses: wp.array2d(dtype=wp.transformf),
    hand: wp.array(dtype=wp.int32),
    target: wp.array(dtype=wp.transformf),
) -> float:
    """Reward the hand for hovering over the workpiece."""
    goal = wp.transform_get_translation(target[world]) + wp.vec3f(0.0, 0.0, 0.238)
    delta = wp.transform_get_translation(poses[world, hand[0]]) - goal
    return wp.exp(-100.0 * wp.dot(delta, delta))


def run(channel: socket.socket | None, trace: Path | None) -> None:
    """Run the simulator. Keep its imports out of the process sending edits."""
    import torch
    from isaaclab_experimental import mdp2
    from isaaclab_experimental.envs import MDP2RLEnv
    from isaaclab_experimental.mdp2 import mdp
    from isaaclab_tasks_experimental.mdp2.reach.config.franka.franka_reach_env_cfg import FrankaReachEnvCfg
    from isaaclab_tasks_experimental.mdp2.reach.reach_env_cfg import ReachPhysicsCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg

    cfg = FrankaReachEnvCfg()
    cfg.sim.physics = ReachPhysicsCfg().newton_mjwarp
    cfg.sim.gravity = (0.0, 0.0, 0.0)
    cfg.scene.num_envs = 1
    cfg.seed = 7
    cfg.scene.ground = None
    cfg.sim.visualizer_cfgs = []
    robot = mdp2.Entity("robot")
    arm = robot.joints("panda_joint.*")
    cfg.task = mdp2.TaskCfg(
        events={name: term for name, term in cfg.task.events.items() if name.startswith("reset_robot")},
        actions={"arm": mdp2.DirectAction(robot.joint_pos_target, subset=arm)},
        observations={
            "policy": {
                "position": mdp2.Observation(
                    mdp.joint_pos_rel,
                    inputs={
                        "joint_pos": robot.joint_pos,
                        "default_joint_pos": robot.default_joint_pos,
                        "joint_ids": arm,
                    },
                )
            }
        },
        rewards={
            "motion": mdp2.Reward(
                mdp.joint_vel_l2, inputs={"joint_vel": robot.joint_vel, "joint_ids": arm}, weight=-0.001
            )
        },
    )
    scene = copy.copy(cfg.scene)
    scene.target = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Target",
        spawn=sim_utils.CuboidCfg(
            size=(0.12, 0.12, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=False),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.46, 0.73, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.448, 0.307, 0.1)),
    )
    task = mdp2.compose(
        cfg.task,
        mdp2.TaskCfg(
            rewards={
                "inspect": mdp2.Reward(
                    mdp2.Term(warp=inspection),
                    inputs={
                        "poses": robot.body_link_pose_w,
                        "hand": robot.bodies("panda_hand"),
                        "target": mdp2.Entity("target").root_link_pose_w,
                    },
                )
            }
        ),
    )
    sequence = {90: "add", 180: "score", 390: "clear", 510: "stop"}
    env = MDP2RLEnv(cfg)
    output = None
    try:
        output = trace.open("w") if trace else None
        env.reset()
        home = torch.tensor([[-0.85, -0.5, 0, -2.2, 0, 1.7, 0.78]], device=env.device)
        reach = torch.tensor([[0.6, 0.1, 0, -2.2, 0, 2.3, 0.78]], device=env.device)
        frame = 0
        progress = 0.0
        pending = None
        print("Ready", flush=True)
        while True:
            start = time.monotonic()
            if channel is None:
                command = sequence.get(frame)
            elif pending is not None or not env.is_captured:
                # Keep stepping while the worker builds. Later commands wait in the socket.
                command = None
                if pending is not None and pending.done():
                    env.apply(pending, at="step")
                    pending = None
            else:
                try:
                    command = channel.recv(32).decode("ascii", errors="replace")
                except BlockingIOError:
                    command = None
            if command == "stop":
                break
            changes = {}
            if command == "add" and "target" not in env.scene.rigid_objects:
                changes = {"scene": scene}
            elif command == "score" and "target" in env.scene.rigid_objects:
                changes = {"task": task}
            elif command == "clear":
                changes = {"scene": cfg.scene, "task": cfg.task}
            if changes:
                if channel is None:
                    env.recompose(**changes, at="step")
                else:
                    pending = env.prepare(**changes)
            # Follow a smooth scripted trajectory. The reward measures alignment, it does not control the arm.
            direction = 1 if "inspect" in env.cfg.task.rewards else -1
            progress = min(1.0, max(0.0, progress + direction / 100))
            action = torch.lerp(home, reach, 0.5 - 0.5 * math.cos(math.pi * progress))
            action[0, 0] += 0.55 * math.sin(frame / 32) * (1 - progress)
            env.step(action)
            if output or command or frame % 30 == 0:
                record = {
                    "step": env.common_step_counter,
                    "episode_step": env.episode_length_buf.item(),
                    "joints": env.scene_data.data("robot", "joint_pos").torch[0].tolist(),
                    "target": env.scene_data.data("target", "root_link_pose_w").torch[0, :3].tolist()
                    if "target" in env.scene.rigid_objects
                    else None,
                    "scores": env.transition.reward_terms.torch[0].tolist(),
                    "graphs": env.num_graphs,
                    "alignment": env.transition.reward_terms.torch[0, -1].item() / env.step_dt
                    if "inspect" in env.cfg.task.rewards
                    else None,
                }
                if output:
                    print(json.dumps(record), file=output, flush=True)
                if command or frame % 30 == 0:
                    print(record, flush=True)
            frame += 1
            if channel:
                time.sleep(max(0, env.step_dt - (time.monotonic() - start)))
    finally:
        if output:
            output.close()
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path)
    parser.add_argument("--send", choices=("add", "score", "clear", "stop"))
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.send and not args.socket:
        parser.error("--send requires --socket")
    if not args.socket:
        run(None, args.trace)
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        if args.send:
            channel.sendto(args.send.encode(), str(args.socket))
            return
        channel.bind(str(args.socket))
        channel.setblocking(False)
        try:
            run(channel, args.trace)
        finally:
            args.socket.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
