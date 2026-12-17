# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Draw MPM sand as a surface instead of individual particles.

Two blocks of sand of different colors are dropped onto a static box. Each block's spawner asks for a surface
with :class:`~isaaclab_newton.sim.spawners.mpm.ParticleSurfaceCfg`; the Newton visualizer then reconstructs the
surface of each block's particles on every frame it renders and shows it, in the block's color, in place of the
particles.

.. code-block:: bash

    uv run isaaclab -p examples/mpm/newton_mpm_isosurface_rendering.py
    uv run isaaclab -p examples/mpm/newton_mpm_isosurface_rendering.py --particles
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import warp as wp
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import resolve_presets
from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--max_steps", type=int, default=-1, help="Stop after this many frames; negative runs forever.")
parser.add_argument("--particles", action="store_true", help="Draw the individual particles instead of the surface.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

FPS = 100.0
VOXEL_SIZE = 0.1
PARTICLES_PER_VOXEL_AXIS = 2.0
PARTICLE_SPACING = VOXEL_SIZE / PARTICLES_PER_VOXEL_AXIS
SAND_COLOR = (0.56, 0.48, 0.33)
DARK_SAND_COLOR = (0.34, 0.24, 0.18)


def create_sim_cfg():
    """Create the simulation config; a fixed grid lets the MPM step be captured as a CUDA graph."""
    from isaaclab_newton.physics import MPMSolverCfg, NewtonCfg

    import isaaclab.sim as sim_utils

    return sim_utils.SimulationCfg(
        dt=1.0 / FPS,
        gravity=(0.0, 0.0, -10.0),
        visualizer_cfgs=VisualizerCfg(
            backend=MultiBackendVisualizerCfg(newton_gl=NewtonGLBackendCfg(particle_color=SAND_COLOR)),
        ),
        physics=NewtonCfg(
            solver_cfg=MPMSolverCfg(
                voxel_size=VOXEL_SIZE, grid_type="fixed", grid_padding=48, max_active_cell_count=1 << 18
            ),
        ),
    )


def create_scene_cfg():
    """Create the ground, a static box and the two blocks of sand that fall onto it."""
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, ParticleSurfaceCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.utils import configclass

    def sand_block(lower_y: float, upper_y: float, color: tuple[float, float, float]) -> MPMGridCfg:
        return MPMGridCfg(
            lower=(-1.0, lower_y, 2.0),
            upper=(1.0, upper_y, 3.5),
            voxel_size=VOXEL_SIZE,
            particles_per_cell=PARTICLES_PER_VOXEL_AXIS,
            particle_placement="cell_center",
            jitter=PARTICLE_SPACING,
            visual_color=color,
            # The surface replaces the particles in the viewer; None draws the particles. Every MPM material of
            # a scene gets the setting, or none does.
            visual_surface=None
            if args_cli.particles
            else ParticleSurfaceCfg(
                voxel_size=PARTICLE_SPACING, mesh_smooth_iterations=1, max_grid_cells=1 << 20, color=color
            ),
        )

    @configclass
    class SurfaceSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg())
        dome_light = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=2500.0))
        box = AssetBaseCfg(
            prim_path="/World/Box",
            spawn=sim_utils.CuboidCfg(
                size=(1.0, 4.0, 1.6),
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    NewtonCollisionCfg(contact_margin=PARTICLE_SPACING),
                ],
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.21, 0.25)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.75, 0.0, 0.8)),
        )
        # Each material has its own surface, drawn with its own settings.
        sand = MPMObjectCfg(prim_path="{ENV_REGEX_NS}/Sand", spawn=sand_block(-1.0, 0.0, SAND_COLOR))
        dark_sand = MPMObjectCfg(prim_path="{ENV_REGEX_NS}/DarkSand", spawn=sand_block(0.0, 1.0, DARK_SAND_COLOR))

    return SurfaceSceneCfg(num_envs=1, env_spacing=0.0)


def run_simulator(sim, scene) -> None:
    """Step the simulation; the visualizer updates the surface on the frames it renders."""
    sim_dt = sim.get_physics_dt()
    count = 0
    while sim.is_running() and (args_cli.max_steps < 0 or count < args_cli.max_steps):
        sim.step(render=False)
        scene.update(sim_dt)
        if sim.is_rendering:
            # Wait for the step on the device. The loop would otherwise queue many steps between two displayed
            # frames, and the view would freeze and then jump.
            wp.synchronize_device(sim.device)
            sim.render()
        count += 1


def main() -> None:
    """Launch and run the example."""
    sim_cfg = resolve_presets(create_sim_cfg(), overrides={"visualizer_cfgs.backend": args_cli.visualizer})
    scene_cfg = create_scene_cfg()
    # The launcher sees the scene too, so that it can add the camera of the viewer's RTX view to it.
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view(eye=(5.0, -8.0, 5.0), target=(0.0, 0.0, 1.5))
        scene = InteractiveScene(scene_cfg, sim)
        # The visualizer finds the materials that ask for a surface through the registered scene.
        sim.register_interactive_scene(scene)
        sim.reset()
        run_simulator(sim, scene)


if __name__ == "__main__":
    main()
