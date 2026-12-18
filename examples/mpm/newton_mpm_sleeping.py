# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move a kinematic sphere through sand with optional particle sleeping.

.. code-block:: bash

    uv run isaaclab example mpm-sleeping --no-sleeping
    uv run --no-sync isaaclab example mpm-sleeping --sleeping

The second command requires Newton's experimental sleeping and compact PIC APIs.
The sphere requests nearby material every substep. The open edges can slump
under full simulation. Sleeping holds those distant edges in place.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from isaaclab.app import add_launcher_args, launch_simulation

if TYPE_CHECKING:
    from newton import Contacts, Control, Model, State
    from newton.solvers import SolverBase, SolverImplicitMPM

    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg


parser = argparse.ArgumentParser(description="Move a kinematic sphere through sand with optional particle sleeping.")
parser.add_argument("--max_steps", type=int, default=480, help="Frames to run. Negative runs until the viewer closes.")
parser.add_argument(
    "--sleeping",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Sleep quiet patches and bound active particles.",
)
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton"])
args_cli = parser.parse_args()

FPS = 60.0
SUBSTEPS = 4
VOXEL_SIZE = 0.04
BALL_RADIUS = 0.12
BED_HEIGHT = 0.08
BALL_HEIGHT = BED_HEIGHT + BALL_RADIUS - 0.02


@wp.kernel(enable_backward=False)
def _move_ball(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    time: wp.array[float],
    dt: float,
):
    omega = 2.0 * wp.pi / 8.0
    t = time[0] + dt
    phase = omega * t
    position = wp.vec3(0.65 * wp.sin(phase), 0.55 * wp.sin(2.0 * phase), BALL_HEIGHT)
    velocity = omega * wp.vec3(0.65 * wp.cos(phase), 1.1 * wp.cos(2.0 * phase), 0.0)
    body_q[0] = wp.transform(position, wp.quat_identity())
    body_qd[0] = wp.spatial_vector(velocity, wp.vec3(0.0))
    time[0] = t


@wp.kernel(enable_backward=False)
def _wake_near_ball(q: wp.array[wp.vec3], body_q: wp.array[wp.transform], wake: wp.array[wp.bool]):
    i = wp.tid()
    # The margin covers the contact stencil and the sphere's travel during one substep.
    wake[i] = wp.length(q[i] - wp.transform_get_translation(body_q[0])) < BALL_RADIUS + 0.16


def create_sim_cfg() -> SimulationCfg:
    """Keep the kinematic controller inside the solver's captured substep."""
    from isaaclab_newton.physics import MPMSolver, MPMSolverCfg, NewtonCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    import isaaclab.sim as sim_utils
    from isaaclab.visualizers import VisualizerCfg

    from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

    class MovingBallSolver(MPMSolver):
        def build(self, model: Model, mode: wp.DeterministicMode, env_template: str | None) -> SolverImplicitMPM:
            self.motion_time = wp.zeros(1, dtype=float, device=model.device)
            return super().build(model, mode, env_template)

        def step(
            self,
            state_in: State,
            state_out: State,
            control: Control,
            contacts: Contacts | None,
            dt: float,
            *,
            observables: SolverBase.Observables | None = None,
        ) -> None:
            q = state_in.particle_q
            wp.launch(_move_ball, 1, inputs=[state_in.body_q, state_in.body_qd, self.motion_time, dt], device=q.device)
            if self.particle_wake is not None:
                wp.launch(_wake_near_ball, q.size, inputs=[q, state_in.body_q, self.particle_wake], device=q.device)
            super().step(state_in, state_out, control, contacts, dt, observables=observables)

    return sim_utils.SimulationCfg(
        dt=1.0 / FPS,
        visualizer_cfgs=VisualizerCfg(
            backend=MultiBackendVisualizerCfg(newton_gl=NewtonGLBackendCfg(particle_color=(0.76, 0.48, 0.18)))
        ),
        physics=NewtonCfg(
            num_substeps=SUBSTEPS,
            solver_cfg=MPMSolverCfg(
                class_type=MovingBallSolver,
                voxel_size=VOXEL_SIZE,
                grid_type="sparse",
                sleeping=args_cli.sleeping,
                max_active_particle_count=16384 if args_cli.sleeping else -1,
                max_active_cell_count=32768,
                max_leaf_node_count=1024,
                max_iterations=25,
                tolerance=1.0e-10,
                velocity_basis="Q1",
                strain_basis="P0",
                collider_basis="S2",
                collider_velocity_mode="forward",
            ),
        ),
    )


def create_scene_cfg() -> InteractiveSceneCfg:
    """Place a kinematic ball in a shallow sand bed on a rigid plane."""
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
    from isaaclab.utils import configclass

    @configclass
    class SleepingSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim_utils.GroundPlaneCfg(
                physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=0.7, dynamic_friction=0.7)
            ),
        )
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
        sand = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            spawn=MPMGridCfg(
                lower=(-1.0, -1.0, 0.0),
                upper=(1.0, 1.0, BED_HEIGHT),
                voxel_size=VOXEL_SIZE,
                particles_per_cell=2.0,
                particle_placement="cell_center",
                jitter=0.0,
                material=MPMParticleMaterialCfg(density=1500.0, young_modulus=1.0e7, friction=0.7),
                visual_color=(0.76, 0.48, 0.18),
            ),
        )
        ball = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Ball",
            spawn=sim_utils.SphereCfg(
                radius=BALL_RADIUS,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    NewtonCollisionCfg(contact_margin=0.0),
                ],
                mass_props=sim_utils.MassCfg(mass=1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.62, 0.36)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, BALL_HEIGHT)),
        )

    return SleepingSceneCfg(num_envs=1, env_spacing=0.0)


def main() -> None:
    """Run the figure-eight trajectory with optional particle sleeping."""
    from isaaclab_tasks.utils import resolve_presets

    sim_cfg = resolve_presets(create_sim_cfg(), overrides={"visualizer_cfgs.backend": args_cli.visualizer})
    with launch_simulation(sim_cfg, args_cli):
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(3.0, -4.0, 2.5), target=(0.0, 0.0, 0.1))
        scene = InteractiveScene(create_scene_cfg(), sim)
        sim.reset()
        frames = 0
        while sim.is_running() and (args_cli.max_steps < 0 or frames < args_cli.max_steps):
            sim.step(visualize=False)
            scene.update(sim.get_physics_dt())
            if sim.needs_visualization_step:
                sim.step_visualization()
            frames += 1
        state = sim.backend_manager.backend.state_0
        if not np.isfinite(state.particle_q.numpy()).all():
            raise RuntimeError("The sand contains nonfinite particle positions.")


if __name__ == "__main__":
    main()
