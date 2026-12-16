# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drag a kinematic sphere through a pool of sand that follows it.

Only the sand around the sphere is simulated. The pool moves with the sphere over a surface that is either
one ground mesh shared by all environments or a sand box in each environment.

.. code-block:: bash

    uv run isaaclab -p examples/mpm/newton_mpm_streaming.py
    uv run isaaclab -p examples/mpm/newton_mpm_streaming.py --surface sandbox --num_envs 4
    uv run isaaclab -p examples/mpm/newton_mpm_streaming.py --no-cache
    uv run isaaclab -p examples/mpm/newton_mpm_streaming.py --isosurface

With the tile cache (the default) the sand the pool leaves is saved and comes back when the sphere returns,
so the track of the first lap is still there on the second. Without it, the pool reuses its particles with
fresh material. ``--cache-property`` names the particle properties the cache keeps besides the positions.

Requires the companion Newton runtime with particle streaming.
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import numpy as np
import warp as wp

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--max_steps", type=int, default=None, help="Frames; negative runs until the viewer closes. Default: two laps."
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments.")
parser.add_argument(
    "--surface",
    choices=("ground", "sandbox"),
    default="ground",
    help="Place the sand on one ground mesh shared by all environments, or on a sand box in each environment.",
)
parser.add_argument(
    "--cache", action=argparse.BooleanOptionalAction, default=True, help="Keep the sand the pool leaves behind."
)
parser.add_argument("--isosurface", action="store_true", help="Draw the sand as a surface instead of particles.")
parser.add_argument(
    "--cache-property",
    nargs="*",
    default=None,
    help="Particle properties the cache keeps, such as particle_qd particle_stress. Default: all.",
)
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()
if args_cli.cache_property is not None and not args_cli.cache:
    parser.error("--cache-property requires the cache")

FPS = 60.0
SUBSTEPS = 4
VOXEL_SIZE = 0.04
BALL_RADIUS = 0.12
STREAM_SIZE = 0.80
STREAM_MARGIN = 0.24
STREAM_TILE = 0.16
SAND_DEPTH = 0.08
SAND_COLOR = (0.56, 0.48, 0.33)
CACHE_SLOT_MULTIPLIER = 1.5
TERRAIN_SIZE = 4.0
"""Side of each environment's ground [m]: its sand box, or its share of the ground all environments stand on."""
ENV_SPACING = 5.0
PATH_HALF_WIDTH = 0.3 * TERRAIN_SIZE
"""Half-extent of the sphere's path along X [m]; the path spans 60 % of the ground."""
PATH_HALF_HEIGHT = 0.225 * TERRAIN_SIZE
"""Half-extent of the sphere's path along Y [m]."""
LAP_TIME = 14.0
"""Time for one lap of the path [s]."""
SURFACE_HEIGHT = {"ground": 0.0, "sandbox": 0.2}[args_cli.surface]
"""Height of the surface the sand rests on [m]."""
SURFACE_PRIM_PATH = {"ground": "/World/Ground.*", "sandbox": "/World/envs/env_.*/SandBox.*"}[args_cli.surface]


@wp.kernel(enable_backward=False)
def _move_balls(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    bodies: wp.array[int],
    origins: wp.array[wp.vec3],
    time: wp.array[float],
    dt: float,
    height: float,
):
    """Carry each environment's sphere along a figure eight around its origin, over most of its ground."""
    env = wp.tid()
    omega = 2.0 * wp.pi / LAP_TIME
    phase = omega * (time[0] + dt)
    position = origins[env] + wp.vec3(PATH_HALF_WIDTH * wp.sin(phase), PATH_HALF_HEIGHT * wp.sin(2.0 * phase), height)
    velocity = omega * wp.vec3(PATH_HALF_WIDTH * wp.cos(phase), 2.0 * PATH_HALF_HEIGHT * wp.cos(2.0 * phase), 0.0)
    body_q[bodies[env]] = wp.transform(position, wp.quat_identity())
    body_qd[bodies[env]] = wp.spatial_vector(velocity, wp.vec3(0.0))
    if env == 0:
        time[0] = time[0] + dt


def create_sim_cfg():
    """Keep the kinematic controller inside the solver's captured substep."""
    from isaaclab_newton.physics import MPMSolver, MPMSolverCfg, NewtonCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    import isaaclab.sim as sim_utils
    from isaaclab.visualizers import VisualizerCfg

    from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

    class MovingBallSolver(MPMSolver):
        def build(self, model, mode, env_template):
            if not model.device.is_cuda:
                raise ValueError("This example requires a CUDA device.")
            solver = super().build(model, mode, env_template)
            self.motion_time = wp.zeros(1, dtype=float, device=model.device)
            self.ball_bodies = None
            self.ball_origins = None
            return solver

        def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
            if self.ball_bodies is not None:
                wp.launch(
                    _move_balls,
                    dim=self.ball_bodies.shape[0],
                    inputs=[
                        state_in.body_q,
                        state_in.body_qd,
                        self.ball_bodies,
                        self.ball_origins,
                        self.motion_time,
                        dt,
                        SURFACE_HEIGHT + SAND_DEPTH + BALL_RADIUS - 0.03,
                    ],
                    device=self.native.model.device,
                )
            super().step(state_in, state_out, control, contacts, dt, observables=observables)

    return sim_utils.SimulationCfg(
        dt=1.0 / FPS,
        visualizer_cfgs=VisualizerCfg(
            backend=MultiBackendVisualizerCfg(newton_gl=NewtonGLBackendCfg(particle_color=SAND_COLOR))
        ),
        physics=NewtonCfg(
            num_substeps=SUBSTEPS,
            solver_cfg=MPMSolverCfg(
                class_type=MovingBallSolver,
                voxel_size=VOXEL_SIZE,
                grid_type="sparse",
                # A bounded grid lets the step, with the pool's update in it, be captured as a CUDA graph. The
                # step's cost grows with this capacity, so it is sized to the pools; an overflow raises.
                max_active_cell_count=8192 * args_cli.num_envs,
                max_iterations=25,
                velocity_basis="Q1",
                strain_basis="P0",
                collider_basis="S2",
                collider_velocity_mode="forward",
                separate_worlds=args_cli.num_envs > 1,
            ),
        ),
    )


def create_scene_cfg():
    """A surface, the sand pool on it and a kinematic sphere in every environment."""
    from isaaclab_newton.assets import MPMObjectCfg, ParticleCacheCfg, StreamingCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import (
        MPMGridCfg,
        MPMParticleMaterialCfg,
        ParticleSurfaceCfg,
        StreamingMPMGridCfg,
    )

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass

    collision = [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True), NewtonCollisionCfg(contact_margin=0.0)]
    half_extent = 0.5 * STREAM_SIZE + STREAM_MARGIN
    grid = {
        # the layer rests on the surface: its box starts at zero height
        "lower": (-half_extent, -half_extent, 0.0),
        "upper": (half_extent, half_extent, SAND_DEPTH),
        "voxel_size": VOXEL_SIZE,
        "particles_per_cell": 2.0,
        "particle_placement": "cell_center",
        "jitter": 0.0,
        "material": MPMParticleMaterialCfg(density=1500.0, young_modulus=1.0e7, friction=0.7),
        "visual_color": SAND_COLOR,
    }
    if args_cli.isosurface:
        # The viewer reconstructs the surface of the pool's sand; the pool's spare slots are skipped.
        grid["visual_surface"] = ParticleSurfaceCfg(
            voxel_size=0.5 * VOXEL_SIZE, max_grid_cells=1 << 20, color=SAND_COLOR
        )
    cache = None
    if args_cli.cache:
        # A cached pool also reserves the spare slots its tiles need.
        sand_spawn = StreamingMPMGridCfg(
            tile_size=STREAM_TILE, simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER, **grid
        )
        cache = ParticleCacheCfg(
            simulation_capacity_multiplier=CACHE_SLOT_MULTIPLIER, cache_property=args_cli.cache_property
        )
    else:
        sand_spawn = MPMGridCfg(**grid)

    @configclass
    class StreamingSceneCfg(InteractiveSceneCfg):
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
        sand = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            spawn=sand_spawn,
            init_state=MPMObjectCfg.InitialStateCfg(pos=(0.0, 0.0, SURFACE_HEIGHT)),
            # The sand is a pool that follows each environment's sphere over the surface.
            streaming=StreamingCfg(
                tracked_body_names="Ball",
                surface_prim_path=SURFACE_PRIM_PATH,
                patch_size=(STREAM_SIZE, STREAM_SIZE),
                tile_size=STREAM_TILE,
                patch_margin=STREAM_MARGIN,
                particle_cache=cache,
            ),
        )
        ball = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Ball",
            spawn=sim_utils.SphereCfg(
                radius=BALL_RADIUS,
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                collision_props=collision,
                mass_props=sim_utils.MassCfg(mass=1.0),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.62, 0.36)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0)),
        )

    scene_cfg = StreamingSceneCfg(num_envs=args_cli.num_envs, env_spacing=ENV_SPACING)
    slab = {"collision_props": collision, "visual_material": sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4))}
    if args_cli.surface == "ground":
        # One static mesh under all environments, with its top at the surface height.
        side = ENV_SPACING * (int(np.ceil(np.sqrt(args_cli.num_envs))) - 1) + TERRAIN_SIZE
        scene_cfg.ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim_utils.MeshCuboidCfg(size=(side, side, 0.2), **slab),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, SURFACE_HEIGHT - 0.1)),
        )
    else:
        # A sand box floor in every environment, with its top at the surface height.
        scene_cfg.sand_box = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/SandBox",
            spawn=sim_utils.CuboidCfg(size=(TERRAIN_SIZE, TERRAIN_SIZE, SURFACE_HEIGHT), **slab),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5 * SURFACE_HEIGHT)),
        )
    return scene_cfg


def start_spheres(sim, scene):
    """Start the spheres' motion and return the sand's pool."""
    backend = sim.backend_manager.backend
    origins = scene.env_origins.cpu().numpy()
    # Start the spheres' motion; the controller runs inside the captured step.
    device = backend.model.device
    bodies = [index for index, label in enumerate(backend.model.body_label) if label.rsplit("/", 1)[-1] == "Ball"]
    backend.solver_ops.ball_bodies = wp.array(bodies, dtype=int, device=device)
    backend.solver_ops.ball_origins = wp.array(origins, dtype=wp.vec3, device=device)
    backend.invalidate_graph()
    return scene["sand"].streaming_pool


def run_simulator(sim, scene, pool):
    """Replay the simulation and validate its final state."""
    backend = sim.backend_manager.backend
    dt = sim.get_physics_dt()
    frames = 0
    max_steps = int(2.0 * LAP_TIME * FPS) if args_cli.max_steps is None else args_cli.max_steps
    while sim.is_running() and (max_steps < 0 or frames < max_steps):
        sim.step(render=False)
        scene.update(dt)
        # Wait for the captured step on the device. The loop would otherwise queue many steps between two
        # displayed frames, and the view would freeze and then jump.
        wp.synchronize_device(sim.device)
        if sim.is_rendering:
            sim.render()
        frames += 1
    pool.check_status()
    for values in (backend.state_0.particle_q, backend.state_0.particle_qd):
        if not np.isfinite(values.numpy()).all():
            raise RuntimeError("The rollout produced nonfinite particle state.")
    # The simulated sand still lies on its surface.
    heights = backend.state_0.particle_q.numpy()[pool.particle_is_dynamic.numpy() != 0][:, 2]
    if heights.min() < SURFACE_HEIGHT - 0.01 or heights.max() > SURFACE_HEIGHT + SAND_DEPTH + 2.0 * BALL_RADIUS:
        raise RuntimeError(f"The sand left its surface: heights {heights.min():.3f} to {heights.max():.3f} m.")
    print(f"[INFO] {len(heights)} simulated particles between {heights.min():.3f} and {heights.max():.3f} m.")


def main():
    """Launch the scene and run it."""
    from isaaclab_tasks.utils import resolve_presets

    sim_cfg = resolve_presets(create_sim_cfg(), overrides={"visualizer_cfgs.backend": args_cli.visualizer})
    scene_cfg = create_scene_cfg()
    # The launcher sees the scene too, so that it can add the camera of the viewer's RTX view to it.
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(4.5, -6.5, 5.5), target=(0.0, 0.0, 0.1))
        scene = InteractiveScene(scene_cfg, sim)
        # The visualizer finds the materials that ask for a surface through the registered scene.
        sim.register_interactive_scene(scene)
        sim.reset()
        pool = start_spheres(sim, scene)
        run_simulator(sim, scene, pool)


if __name__ == "__main__":
    main()
