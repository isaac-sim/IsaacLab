<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

# ANYmal C on streaming MPM snow

Two velocity-tracking tasks of the ANYmal C on ground that is covered with 8 cm of light snow:

| Task | Ground | Layout |
| --- | --- | --- |
| `IsaacContrib-Velocity-MPM-Flat-AnymalC` | a plane | `flat_env_cfg.py`, as `IsaacContrib-Velocity-Flat-AnymalC` |
| `IsaacContrib-Velocity-MPM-Rough-AnymalC` | generated rough terrain: stairs, boxes, slopes | `rough_env_cfg.py`, as `IsaacContrib-Velocity-Rough-AnymalC` |

The snow is a Newton MPM particle pool that follows the robot: only a 1.6 m patch around each robot is
simulated (see *Streaming a particle pool* in the MPM guide). As in the rigid tasks, the rough environment is
the base and the flat environment changes it.

The tasks show:

- a streaming pool on an `MPMObjectCfg`, with a tile cache by default and without it under
  `presets=no_cache`;
- the kinds of surface a pool can lie on: a plane or a terrain mesh that all environments share, or, in the
  flat task under `presets=testbed`, a test bed in every environment;
- the snow drawn as a surface instead of particles (`ParticleSurfaceCfg` on the spawner);
- MJWarp for the robot and implicit MPM for the snow in one coupled solver, with the feet as the bodies
  the snow acts on;
- per-shape MPM collider settings (`MPMCollisionCfg`) on the foot colliders through the robot spawner's
  `collision_props`.

## Play

Observations, actions and the robot's solver settings are those of the rigid task of the same ground, so a
policy of that task trained with `physics=newton_mjwarp` runs here unchanged.

**Flat.** The policy published for `IsaacContrib-Velocity-Flat-AnymalC` works. Playing that task once with
`--checkpoint pretrained` downloads it to
`.pretrained_checkpoints/.../IsaacContrib-Velocity-Flat-AnymalC_newtonmjwarp_none_rsl_rl.pt`:

```bash
uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Velocity-MPM-Flat-AnymalC \
  --num_envs 4 --viz newton --checkpoint <path to that checkpoint>
```

**Rough.** No MJWarp policy is published for `IsaacContrib-Velocity-Rough-AnymalC`; the published one is
trained with PhysX and falls under MJWarp. Train one on the rigid task, which takes about 15 minutes on an
RTX 5090, and play it here:

```bash
uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Velocity-Rough-AnymalC \
  physics=newton_mjwarp --num_envs 4096
uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Velocity-MPM-Rough-AnymalC \
  --num_envs 4 --viz newton --checkpoint logs/rsl_rl/anymal_c_rough/<run>/model_1499.pt
```

Add `presets=no_cache` for the pool without the tile cache. With the cache, the snow that leaves the pool is
saved tile by tile and restored when the robot comes back; without it, the pool reuses its particles as
fresh snow.

In the flat task, add `presets=testbed` to put the snow of every environment on its own 6 m test bed instead
of the shared ground plane. The two presets combine: `presets=testbed,no_cache`.

## Notes

- The policies were trained on rigid ground. The snow is light and loose (200 kg/m^3, friction 0.5), so the
  feet go through it and stand on the ground.
- The force of the snow on the feet is under-relaxed (`proxy_relaxation=0.1`). At full strength the
  published policy falls.
- Newton's contact sensor is not available under the coupled solver. The rewards of the rigid tasks that
  read it (feet air time, thigh contacts) are left out, and an episode ends on the tilt of the trunk
  instead of a trunk contact. Training on these tasks has not been tried.
- On the rough terrain a few snow particles, under 1 % of a pool, slip through the terrain mesh at the edge
  of the pool. A floor 3 m under the terrain stops their fall, and the pool takes them back when the robot
  has moved on. Without the floor they fall without end and the grid runs out of its reserved nodes.
- The height scan of the rough task sees the terrain, not the snow on it.
- A pool stays on its surface. At the edge of a test bed it cannot follow the robot any further, and the ring
  of snow that the pool holds in place stands in the robot's way: on a 3 m bed the published policy fell
  44 times in 16 robots over 18 s, against 5 times on the shared ground. Under `presets=testbed` the bed is therefore 6 m wide and an
  episode ends 1 m before the edge (`TEST_BED_KEEP_OUT` in `env_cfg/termination_cfg.py`).
- The snow surface is updated in the simulation's render step. A viewer (`--viz newton`) runs that step;
  the `--video` recorder does not, so its clips show the particles.
- 16 environments take about 9 GB of GPU memory in the flat task and 12 GB in the rough task. The MPM grid capacity scales with the number of
  environments (`ACTIVE_CELLS_PER_ENV` in `env_cfg/physics_cfg.py`).
- The tasks need a Newton build with particle streaming.
