# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab port of Newton's granular implicit-MPM example.

A block of granular material is dropped onto static box colliders. The example
shows the intended Isaac Lab MPM path: configure
:class:`~isaaclab_newton.physics.MPMSolverCfg`, add an
:class:`~isaaclab_newton.assets.MPMObject` to an
:class:`~isaaclab.scene.InteractiveScene`, and let the solver
configuration own solver creation and stepping. Use ``--surface`` to split the
block into two materials and reconstruct each surface in a different color.

.. code-block:: bash

    uvx isaaclab example mpm-granular
    uvx isaaclab example mpm-granular --surface
"""

from __future__ import annotations

import argparse
import math
from types import SimpleNamespace

from isaaclab_visualizers.newton import NewtonGLBackendCfg

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.utils import resolve_presets
from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

parser = argparse.ArgumentParser(description="Newton implicit MPM granular example.")
parser.add_argument(
    "--max_steps",
    type=int,
    default=-1,
    help="Stop after this many frames; negative runs forever.",
)
parser.add_argument("--collider", default="cube", choices=["cube", "wedge", "concave", "none"], help="Collider set.")
parser.add_argument(
    "--voxel_size",
    type=float,
    default=0.1,
    help="MPM grid voxel size [m].",
)
parser.add_argument("--substeps", type=int, default=1, help="Solver substeps per frame.")
parser.add_argument("--surface", action="store_true", help="Draw two sand surfaces in Newton GL or RTX.")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton"])
args_cli = parser.parse_args()


FPS = 100.0
GRAVITY = (0.0, 0.0, -10.0)
VOXEL_SIZE = float(args_cli.voxel_size)

# Solver settings that differ from the MPMSolverCfg defaults. A fixed grid has a
# static topology, so the MPM step can be captured as a CUDA graph.
# ``grid_padding`` sizes the frozen grid to contain the block as it falls and
# spreads over the colliders, and ``max_active_cell_count`` bounds the per-step
# active set so the graph-captured allocations stay static.
GRID_TYPE = "fixed"
GRID_PADDING = 48
MAX_ACTIVE_CELL_COUNT = 1 << 18

# Granular block, emitted as a jittered particle grid.
EMIT_LO = (-1.0, -1.0, 2.0)
EMIT_HI = (1.0, 1.0, 3.5)
PARTICLES_PER_VOXEL_AXIS = 2.0
PARTICLE_SPACING = VOXEL_SIZE / PARTICLES_PER_VOXEL_AXIS
PARTICLE_JITTER = PARTICLE_SPACING
COLLIDER_MARGIN = PARTICLE_SPACING

PARTICLE_COLOR = (0.66, 0.43, 0.16)
CAMERA_EYE = (5.0, -8.0, 5.0)
CAMERA_TARGET = (0.0, 0.0, 1.5)

IDENTITY_ROT = (0.0, 0.0, 0.0, 1.0)
Y_ROT_45_DEG = (0.0, math.sin(math.pi / 8.0), 0.0, math.cos(math.pi / 8.0))
Y_ROT_NEG_45_DEG = (0.0, -math.sin(math.pi / 8.0), 0.0, math.cos(math.pi / 8.0))


def create_sim_cfg():
    """Create the Isaac Lab simulation config that the MPM manager drives."""
    from isaaclab_newton.physics import MPMSolverCfg, NewtonCfg

    import isaaclab.sim as sim_utils

    return sim_utils.SimulationCfg(
        dt=1.0 / FPS,
        gravity=GRAVITY,
        visualizer_cfgs=VisualizerCfg(
            backend=MultiBackendVisualizerCfg(newton_gl=NewtonGLBackendCfg(particle_color=PARTICLE_COLOR)),
        ),
        physics=NewtonCfg(
            solver_cfg=MPMSolverCfg(
                voxel_size=VOXEL_SIZE,
                grid_type=GRID_TYPE,
                grid_padding=GRID_PADDING,
                max_active_cell_count=MAX_ACTIVE_CELL_COUNT,
            ),
            num_substeps=args_cli.substeps,
        ),
    )


def create_scene_cfg():
    """Create an Isaac Lab scene config using declarative assets."""
    from isaaclab_newton.assets import MPMObjectCfg
    from isaaclab_newton.sim.schemas import NewtonCollisionCfg
    from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, ParticleSurfaceCfg

    import isaaclab.sim as sim_utils
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sim.spawners.materials import UsdPhysicsRigidBodyMaterialCfg
    from isaaclab.utils import configclass

    def collider_cfg(prim_path: str, center, half_extents, orientation, friction: float = 0.1) -> AssetBaseCfg:
        return AssetBaseCfg(
            prim_path=prim_path,
            spawn=sim_utils.CuboidCfg(
                size=(2.0 * half_extents[0], 2.0 * half_extents[1], 2.0 * half_extents[2]),
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
                    NewtonCollisionCfg(contact_margin=COLLIDER_MARGIN),
                ],
                physics_material=UsdPhysicsRigidBodyMaterialCfg(
                    static_friction=friction,
                    dynamic_friction=friction,
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.18, 0.21, 0.25),
                    roughness=0.24,
                    metallic=0.18,
                ),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=center, rot=orientation),
        )

    def sand_block(lower_y: float, upper_y: float, color: tuple[float, float, float]) -> MPMGridCfg:
        return MPMGridCfg(
            lower=(EMIT_LO[0], lower_y, EMIT_LO[2]),
            upper=(EMIT_HI[0], upper_y, EMIT_HI[2]),
            voxel_size=VOXEL_SIZE,
            particles_per_cell=PARTICLES_PER_VOXEL_AXIS,
            particle_placement="cell_center",
            jitter=PARTICLE_JITTER,
            visual_color=color,
            visual_surface=ParticleSurfaceCfg(
                voxel_size=PARTICLE_SPACING, mesh_smooth_iterations=1, max_grid_cells=1 << 20, color=color
            )
            if args_cli.surface
            else None,
        )

    @configclass
    class GranularSceneCfg(InteractiveSceneCfg):
        """Scene containing static colliders and granular material."""

        ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim_utils.GroundPlaneCfg(),
        )

        dome_light = AssetBaseCfg(
            prim_path="/World/DomeLight",
            spawn=sim_utils.DomeLightCfg(intensity=2500.0, color=(0.78, 0.78, 0.78)),
        )

        media = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/GranularMedia",
            spawn=sand_block(EMIT_LO[1], 0.0 if args_cli.surface else EMIT_HI[1], PARTICLE_COLOR),
        )
        if args_cli.surface:
            dark_sand = MPMObjectCfg(
                prim_path="{ENV_REGEX_NS}/DarkSand", spawn=sand_block(0.0, EMIT_HI[1], (0.34, 0.24, 0.18))
            )

        if args_cli.collider == "cube":
            cube = collider_cfg("/World/Colliders/Cube", (0.75, 0.0, 0.8), (0.5, 2.0, 0.8), IDENTITY_ROT)
        elif args_cli.collider == "wedge":
            wedge = collider_cfg("/World/Colliders/Wedge", (0.1, 0.0, 0.5), (0.5, 2.0, 0.5), Y_ROT_45_DEG)
        elif args_cli.collider == "concave":
            left_ramp = collider_cfg("/World/Colliders/LeftRamp", (-0.7, 0.0, 0.8), (1.0, 2.0, 0.25), Y_ROT_45_DEG)
            right_ramp = collider_cfg("/World/Colliders/RightRamp", (0.7, 0.0, 0.8), (1.0, 2.0, 0.25), Y_ROT_NEG_45_DEG)

    return GranularSceneCfg(num_envs=1, env_spacing=0.0)


def particle_count(scene) -> int:
    """Return the number of MPM particles in the scene."""
    return sum(media.num_instances * media.particles_per_object for media in scene.deformable_objects.values())


def keep_running(sim, count: int) -> bool:
    """Return whether the example loop should continue this frame."""
    if args_cli.max_steps >= 0 and count >= args_cli.max_steps:
        return False
    return sim.is_running()


def run_simulator(sim, scene) -> None:
    """Run the MPM simulation using Isaac Lab's scene and physics-manager loop."""
    sim_dt = sim.get_physics_dt()
    count = 0
    while keep_running(sim, count):
        sim.step(visualize=False)
        scene.update(sim_dt)
        if sim.needs_visualization_step:
            sim.step_visualization()
        count += 1


def main() -> None:
    """Launch and run the Isaac Lab MPM granular example."""
    sim_cfg = resolve_presets(create_sim_cfg(), overrides={"visualizer_cfgs.backend": args_cli.visualizer})
    scene_cfg = create_scene_cfg()
    with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene

        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view(eye=CAMERA_EYE, target=CAMERA_TARGET)
        scene = InteractiveScene(scene_cfg, sim)
        sim.register_interactive_scene(scene)
        sim.reset()
        print(
            f"[INFO]: Isaac Lab Newton granular MPM example ready. Spawned {particle_count(scene)} particles.",
            flush=True,
        )
        run_simulator(sim, scene)


if __name__ == "__main__":
    main()
