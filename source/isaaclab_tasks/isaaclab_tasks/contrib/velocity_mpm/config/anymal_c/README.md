<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: BSD-3-Clause
-->

# ANYmal C on streaming MPM snow

`IsaacContrib-Velocity-MPM-AnymalC` is the flat velocity-tracking task of the ANYmal C on ground that is
covered with 8 cm of light snow. The snow is a Newton MPM particle pool that follows the robot: only a
1.6 m patch around each robot is simulated (see *Streaming a particle pool* in the MPM guide).

The task shows three things:

- a streaming pool on an `MPMObjectCfg`, with a tile cache by default and without it under
  `presets=no_cache`;
- MJWarp for the robot and implicit MPM for the snow in one coupled solver, with the feet as the bodies
  the snow acts on;
- per-shape MPM collider settings (`MPMCollisionCfg`) on the foot colliders through the robot spawner's
  `collision_props`.

## Play

Observations, actions and the robot's solver settings are those of `IsaacContrib-Velocity-Flat-AnymalC`,
so the policy published for that task with `physics=newton_mjwarp` runs here unchanged. Playing that task
once with `--checkpoint pretrained` downloads the policy to
`.pretrained_checkpoints/.../IsaacContrib-Velocity-Flat-AnymalC_newtonmjwarp_none_rsl_rl.pt`:

```bash
uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Velocity-MPM-AnymalC \
  --num_envs 4 --viz newton --checkpoint <path to that checkpoint>
```

Add `presets=no_cache` for the pool without the tile cache. With the cache, the snow that leaves the pool is
saved tile by tile and restored when the robot comes back; without it, the pool reuses its particles as
fresh snow.

## Notes

- The policy was trained on rigid ground. The snow is light and loose (200 kg/m^3, friction 0.5), so the
  feet go through it and stand on the ground.
- The force of the snow on the feet is under-relaxed (`proxy_relaxation=0.1`). At full strength the
  published policy falls.
- Newton's contact sensor is not available under the coupled solver. The rewards of the flat task that
  read it (feet air time, thigh contacts) are left out, and an episode ends on the tilt of the trunk
  instead of a trunk contact. Training on this task has not been tried.
- 16 environments take about 9 GB of GPU memory. The MPM grid capacity scales with the number of
  environments (`ACTIVE_CELLS_PER_ENV` in `env_cfg/physics_cfg.py`).
- The task needs a Newton build with particle streaming.
