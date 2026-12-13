# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Benchmark two finite-horizon MDP2 tasks on Newton with a fixed policy.

Run with ``uv run python scripts/benchmarks/benchmark_mdp2_particles.py --solver vbd``
or ``--solver mpm``. The tasks steer a cloth patch toward a target velocity or brake
a moving block of particles. Each action changes horizontal velocity uniformly.
"""

from __future__ import annotations

import argparse
import statistics
import time

import newton
import torch
import warp as wp
from isaaclab_experimental import mdp2
from isaaclab_newton.assets.deformable_object.deformable_object_data import DeformableObjectData
from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData
from isaaclab_newton.physics import (
    MPMSolverCfg,
    NewtonBackend,
    NewtonBackendCfg,
    NewtonCfg,
    NewtonManager,
    VBDSolverCfg,
)
from newton.solvers import SolverImplicitMPM

from isaaclab.utils.warp import ProxyArray


@wp.func
def read_vector(world: int, axis: int, value: wp.array(dtype=wp.vec3)) -> float:
    return value[world][axis]


@wp.func
def track_speed(world: int, velocity: wp.array(dtype=wp.vec3), target: float) -> float:
    return -wp.pow(velocity[world][0] - target, 2.0)


@wp.kernel
def push(velocity: wp.array(dtype=wp.vec3), impulse: wp.array2d(dtype=float)):
    world, particle = wp.tid()
    index = world * (velocity.shape[0] // impulse.shape[0]) + particle
    velocity[index] += wp.vec3(impulse[world, 0], 0.0, 0.0)


def build_backend(solver, worlds, device, dt):
    local = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    if solver == "mpm":
        for model in (local, builder):
            SolverImplicitMPM.register_custom_attributes(model)
        local.add_particle_grid(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.1, 0.0, 0.0),
            dim_x=8,
            dim_y=8,
            dim_z=8,
            cell_x=0.01,
            cell_y=0.01,
            cell_z=0.01,
            mass=0.001,
            jitter=0.0,
            radius_mean=0.005,
        )
        cfg = MPMSolverCfg(
            separate_worlds=True,
            grid_type="fixed",
            grid_padding=4,
            max_active_cell_count=4096,
            max_iterations=2,
            solver="jacobi",
            warmstart_mode="none",
            transfer_scheme="pic",
            voxel_size=0.02,
        )
    else:
        local.add_cloth_grid(
            pos=wp.vec3(0.0),
            rot=wp.quat_identity(),
            vel=wp.vec3(0.0),
            dim_x=31,
            dim_y=31,
            cell_x=0.01,
            cell_y=0.01,
            mass=0.01,
        )
        cfg = VBDSolverCfg(iterations=2)
    for _ in range(worlds):
        builder.add_world(local)
    cfg.class_type.prepare_builder(cfg, builder)
    physics = NewtonCfg(solver_cfg=cfg)
    manager = NewtonManager(physics)
    manager.backend = NewtonBackend(NewtonBackendCfg(physics_cfg=physics, device=device), builder, dt=dt)
    manager.backend.init_solver()
    return manager


class ParticleScene:
    """Expose the live particle means and the action buffer to the compiled MDP."""

    def __init__(self, solver, worlds, device, dt):
        manager = build_backend(solver, worlds, device, dt)
        self.backend = manager.backend
        self.count = self.backend.model.particle_count // worlds
        offsets = wp.from_torch(torch.arange(worlds, device=device, dtype=torch.int32) * self.count)
        data_type = MPMObjectData if solver == "mpm" else DeformableObjectData
        self.particles = data_type(offsets, self.count, worlds, device, backend_manager=manager)
        self.impulse = ProxyArray(wp.zeros((worlds, 1), dtype=float, device=device))
        self.schema = mdp2.SceneSchema(
            worlds,
            dt,
            {
                "object": mdp2.EntitySchema(
                    names={"control": ("x",)},
                    fields={
                        "impulse": mdp2.FieldSchema(("control",), writable=True),
                        "position": mdp2.FieldSchema(dtype=wp.vec3),
                        "velocity": mdp2.FieldSchema(dtype=wp.vec3),
                    },
                )
            },
        )

    def data(self, entity, field):
        if field == "impulse":
            return self.impulse
        return self.particles.root_pos_w if field == "position" else self.particles.root_vel_w

    def entity(self, name):
        return self.particles

    def commit(self, mask, fields):
        """The action buffer is read directly by the physics step."""

    def refresh(self):
        self.particles.update(self.schema.step_dt)
        return self.particles.root_pos_w, self.particles.root_vel_w


def run(solver, worlds, steps, device):
    scene = ParticleScene(solver, worlds, device, 0.001)
    obj = mdp2.Entity("object")
    vector = mdp2.Term(warp=read_vector, shape=("worlds", 3))
    target = 0.0 if solver == "mpm" else 0.1
    task = mdp2.TaskCfg(
        actions={"push": mdp2.DirectAction(obj.impulse, scale=0.2 / (5 + 5 * steps))},
        observations={
            "policy": {
                "position": mdp2.Observation(vector, inputs={"value": obj.position}),
                "velocity": mdp2.Observation(vector, inputs={"value": obj.velocity}),
            }
        },
        rewards={
            "tracking": mdp2.Reward(
                mdp2.Term(warp=track_speed), inputs={"velocity": obj.velocity}, params={"target": target}
            )
        },
    )
    builder = mdp2.MDPBuilder(scene.schema)
    builder.add_task(task)
    mdp = builder.finalize(device=device, backend="warp")
    state = mdp.state(scene)
    transition = mdp.transition()
    actions = ProxyArray(wp.full((worlds, 1), -0.5 if solver == "mpm" else 0.5, dtype=float, device=device))

    def step():
        mdp2.apply_actions(mdp, state, actions)
        wp.launch(
            push,
            dim=(worlds, scene.count),
            inputs=[scene.backend.state_0.particle_qd, scene.impulse.warp],
            device=device,
        )
        scene.backend.step()
        scene.refresh()
        mdp2.evaluate(mdp, state, transition)
        mdp2.observe(mdp, state, transition.observations, transition.done)

    for _ in range(5):
        step()
    for name, fn in (("refresh", scene.refresh), ("step", step)):
        times = []
        for _ in range(5):
            wp.synchronize_device(device)
            start = time.perf_counter()
            for _ in range(steps):
                fn()
            wp.synchronize_device(device)
            times.append((time.perf_counter() - start) * 1e6 / steps)
        print(solver, name, statistics.median(times), "us", flush=True)
    scene.backend.solver_ops.check_step()
    live = scene.backend.state_0
    for observed, values in zip(scene.refresh(), (live.particle_q, live.particle_qd), strict=True):
        expected = wp.to_torch(values).reshape(worlds, scene.count, 3).mean(dim=1)
        torch.testing.assert_close(observed.torch, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        transition.observations["policy"].torch,
        torch.cat([v.torch for v in scene.refresh()], dim=1),
        atol=1e-5,
        rtol=1e-5,
    )
    print(transition.observations["policy"].torch[0], transition.rewards.torch[0])
    scene.backend.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("mpm", "vbd"), required=True)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    run(args.solver, args.worlds, args.steps, "cuda:0")
