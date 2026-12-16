# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Write a word in sand with several spheres, each followed by its own pool of sand.

Six kinematic spheres in one environment draw the letters of NVIDIA, one sphere for each letter. Every sphere
starts above its own letter. Only the sand around each sphere is simulated. The pools share one
tile cache, which keeps the sand they leave, so the letters stay when the spheres move on.

.. code-block:: bash

    uv run isaaclab -p examples/mpm/newton_mpm_streaming_multiobject.py
    uv run isaaclab -p examples/mpm/newton_mpm_streaming_multiobject.py --particles

By default the sand is drawn as a surface, which also shows the sand the pools have left. With ``--particles``
only the sand inside the pools is drawn.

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
    "--max_steps", type=int, default=None, help="Frames; negative runs until the viewer closes. Default: one writing."
)
parser.add_argument("--particles", action="store_true", help="Draw the particles of the pools instead of the surface.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

FPS = 60.0
SUBSTEPS = 4
VOXEL_SIZE = 0.04
BALL_RADIUS = 0.12
STREAM_SIZE = 0.80
STREAM_MARGIN = 0.24
STREAM_TILE = 0.16
SAND_DEPTH = 0.08
SAND_COLOR = (0.56, 0.48, 0.33)
POOL_SLOT_MULTIPLIER = 1.5
"""Simulation slots of one pool divided by the particles its footprint holds."""

LETTER_WIDTH = 0.5
LETTER_HEIGHT = 0.8
LETTER_PITCH = 0.75
"""Distance between the left edges of neighboring letters [m]."""
WRITING_SPEED = 0.25
"""Speed of a sphere along its path [m/s]."""
WRITING_HEIGHT = SAND_DEPTH + BALL_RADIUS - 0.04
"""Height of a sphere's center while it writes [m]; its lowest point is 0.04 m below the sand surface."""
TRAVEL_HEIGHT = SAND_DEPTH + BALL_RADIUS + 0.15
"""Height of a sphere's center while it moves without writing [m]."""

W, H = LETTER_WIDTH, LETTER_HEIGHT
STROKES = {
    "N": [(0.0, 0.0), (0.0, H), (W, 0.0), (W, H)],
    "V": [(0.0, H), (0.5 * W, 0.0), (W, H)],
    "I": [(0.5 * W, H), (0.5 * W, 0.0)],
    "D": [(0.0, 0.0), (0.0, H), (0.55 * W, H), (W, 0.72 * H), (W, 0.28 * H), (0.55 * W, 0.0), (0.0, 0.0)],
    # the right leg is retraced up to the bar
    "A": [(0.0, 0.0), (0.5 * W, H), (W, 0.0), (0.75 * W, 0.5 * H), (0.25 * W, 0.5 * H)],
}
"""One stroke per letter, as points in the letter's box with the origin at its lower left corner [m]."""
WORD = "NVIDIA"
"""The word to write. Each letter gets its own sphere."""


def writer_paths(dt: float) -> np.ndarray:
    """Return each sphere's position [m] at every solver step, shape ``(spheres, steps, 3)``.

    A sphere starts above the first point of its letter, lowers into the sand, follows the stroke, and rises.
    """
    left = -0.5 * ((len(WORD) - 1) * LETTER_PITCH + LETTER_WIDTH)
    paths = []
    for slot, letter in enumerate(WORD):
        stroke = [(left + slot * LETTER_PITCH + x, y - 0.5 * LETTER_HEIGHT) for x, y in STROKES[letter]]
        points = [
            (*stroke[0], TRAVEL_HEIGHT),
            *((x, y, WRITING_HEIGHT) for x, y in stroke),
            (*stroke[-1], TRAVEL_HEIGHT),
        ]
        points = np.asarray(points)
        # sample the polyline at a constant speed
        lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        travelled = np.concatenate(([0.0], np.cumsum(lengths)))
        distances = np.arange(0.0, travelled[-1], WRITING_SPEED * dt)
        paths.append(np.stack([np.interp(distances, travelled, points[:, axis]) for axis in range(3)], axis=1))
    # a sphere that has finished stays at the end of its path
    steps = max(len(path) for path in paths)
    return np.stack([np.concatenate((path, np.repeat(path[-1:], steps - len(path), axis=0))) for path in paths])


@wp.kernel(enable_backward=False)
def _move_writers(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    bodies: wp.array[int],
    paths: wp.array2d[wp.vec3],
    step: wp.array[int],
    dt: float,
):
    """Place each sphere on its path and give it the velocity toward its next position."""
    writer = wp.tid()
    last = paths.shape[1] - 1
    current = wp.min(step[0], last)
    position = paths[writer, current]
    velocity = (paths[writer, wp.min(current + 1, last)] - position) / dt
    body_q[bodies[writer]] = wp.transform(position, wp.quat_identity())
    body_qd[bodies[writer]] = wp.spatial_vector(velocity, wp.vec3(0.0))
    if writer == 0:
        step[0] = step[0] + 1


def create_sim_cfg():
    """Keep the kinematic controller inside the solver's substep."""
    from isaaclab_newton.physics import MPMSolver, MPMSolverCfg, NewtonCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    import isaaclab.sim as sim_utils
    from isaaclab.visualizers import VisualizerCfg

    from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

    class WritingSolver(MPMSolver):
        def build(self, model, mode, env_template):
            if not model.device.is_cuda:
                raise ValueError("This example requires a CUDA device.")
            solver = super().build(model, mode, env_template)
            self.writer_step = wp.zeros(1, dtype=int, device=model.device)
            self.writer_bodies = None
            self.writer_paths = None
            return solver

        def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
            if self.writer_bodies is not None:
                wp.launch(
                    _move_writers,
                    dim=self.writer_bodies.shape[0],
                    inputs=[
                        state_in.body_q,
                        state_in.body_qd,
                        self.writer_bodies,
                        self.writer_paths,
                        self.writer_step,
                        dt,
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
                class_type=WritingSolver,
                voxel_size=VOXEL_SIZE,
                grid_type="sparse",
                # A bounded grid lets the step, with the pools' update in it, be captured as a CUDA graph. The
                # step's cost grows with this capacity, so it is sized to the pools; an overflow raises.
                max_active_cell_count=32768,
                max_iterations=25,
                velocity_basis="Q1",
                strain_basis="P0",
                collider_basis="S2",
                collider_velocity_mode="forward",
            ),
        ),
    )


def create_scene_cfg(paths: np.ndarray):
    """A ground slab, the sand pools on it and one kinematic sphere for each letter."""
    from isaaclab_newton.assets import MPMObjectCfg, ParticleCacheCfg, StreamingCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import MPMParticleMaterialCfg, ParticleSurfaceCfg, StreamingMPMGridCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass

    collision = [sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True), NewtonCollisionCfg(contact_margin=0.0)]
    half_extent = 0.5 * STREAM_SIZE + STREAM_MARGIN

    @configclass
    class WritingSceneCfg(InteractiveSceneCfg):
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
        ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim_utils.MeshCuboidCfg(
                size=(8.0, 5.0, 0.2),
                collision_props=collision,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.4, 0.4, 0.4)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.1)),
        )
        sand = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Sand",
            spawn=StreamingMPMGridCfg(
                # the footprint of one pool; the slots are shared by the pools of all spheres
                lower=(-half_extent, -half_extent, 0.0),
                upper=(half_extent, half_extent, SAND_DEPTH),
                voxel_size=VOXEL_SIZE,
                particles_per_cell=2.0,
                particle_placement="cell_center",
                jitter=0.0,
                material=MPMParticleMaterialCfg(density=1500.0, young_modulus=1.0e7, friction=0.7),
                visual_color=SAND_COLOR,
                visual_surface=None
                if args_cli.particles
                else ParticleSurfaceCfg(voxel_size=0.5 * VOXEL_SIZE, max_grid_cells=1 << 21, color=SAND_COLOR),
                tile_size=STREAM_TILE,
                simulation_capacity_multiplier=len(WORD) * POOL_SLOT_MULTIPLIER,
            ),
            streaming=StreamingCfg(
                # several anchors in one environment: their pools share the slots and the tile cache
                tracked_body_names=[f"Ball{slot}" for slot in range(len(WORD))],
                surface_prim_path="/World/Ground.*",
                patch_size=(STREAM_SIZE, STREAM_SIZE),
                tile_size=STREAM_TILE,
                patch_margin=STREAM_MARGIN,
                particle_cache=ParticleCacheCfg(simulation_capacity_multiplier=len(WORD) * POOL_SLOT_MULTIPLIER),
            ),
        )

    scene_cfg = WritingSceneCfg(num_envs=1, env_spacing=0.0)
    for slot, path in enumerate(paths):
        setattr(
            scene_cfg,
            f"ball_{slot}",
            RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Ball{slot}",
                spawn=sim_utils.SphereCfg(
                    radius=BALL_RADIUS,
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True, kinematic_enabled=True),
                    collision_props=collision,
                    mass_props=sim_utils.MassCfg(mass=1.0),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.62, 0.36)),
                ),
                # each pool starts under its sphere
                init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(float(value) for value in path[0])),
            ),
        )
    return scene_cfg


def start_writing(sim, scene, paths: np.ndarray):
    """Start the spheres along their letters and return the sand's pool."""
    backend = sim.backend_manager.backend
    names = [f"Ball{slot}" for slot in range(len(WORD))]
    device = backend.model.device
    labels = [label.rsplit("/", 1)[-1] for label in backend.model.body_label]
    backend.solver_ops.writer_bodies = wp.array([labels.index(name) for name in names], dtype=int, device=device)
    backend.solver_ops.writer_paths = wp.array(paths, dtype=wp.vec3, device=device)
    backend.invalidate_graph()
    return scene["sand"].streaming_pool


def run_simulator(sim, scene, pool, frames_to_write: int):
    """Step until the word is written, then validate the final state."""
    backend = sim.backend_manager.backend
    dt = sim.get_physics_dt()
    max_steps = frames_to_write if args_cli.max_steps is None else args_cli.max_steps
    frames = 0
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
    kept = sum(pool.particle_cache.cached_particle_counts)
    print(f"[INFO] {frames} frames; {kept} particles are kept outside the pools.")


def main():
    """Launch the scene and write the word."""
    from isaaclab_tasks.utils import resolve_presets

    paths = writer_paths(1.0 / (FPS * SUBSTEPS))
    sim_cfg = resolve_presets(create_sim_cfg(), overrides={"visualizer_cfgs.backend": args_cli.visualizer})
    scene_cfg = create_scene_cfg(paths)
    # The launcher sees the scene too, so that it can add the camera of the viewer's RTX view to it.
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(0.0, -3.2, 4.6), target=(0.0, 0.0, 0.0))
        scene = InteractiveScene(scene_cfg, sim)
        # The visualizer finds the materials that ask for a surface through the registered scene.
        sim.register_interactive_scene(scene)
        sim.reset()
        pool = start_writing(sim, scene, paths)
        run_simulator(sim, scene, pool, paths.shape[1] // SUBSTEPS + 30)


if __name__ == "__main__":
    main()
