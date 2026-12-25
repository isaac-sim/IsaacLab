# Franka Pour with MDP2

In `IsaacContrib-Franka-Pour-MDP2`, a Franka arm has 12 seconds to grasp a cup and pour at least
70% of its particles into a receiver. Newton couples the arm and cups in MJWarp to granular
material in implicit MPM. Use a CUDA device.

## Train and play

Run a two-update PPO check from the repository root.

```bash
uv run isaaclab train --rl_library rsl_rl --task IsaacContrib-Franka-Pour-MDP2 \
    --num_envs 8 --device cuda:0 --seed 42 --max_iterations 2 physics=newton_mjwarp
```

Omit `--max_iterations` for the default 3,000 updates. Scale `--num_envs` to GPU memory.
Playback samples uniformly from 32 `reach` starts in one world. The cup starts on the
table, so the policy must perform the full task.

```bash
uv run isaaclab play --rl_library rsl_rl --task IsaacContrib-Franka-Pour-MDP2 \
    --checkpoint /path/to/model.pt --device cuda:0 --viz newton
```

## Migrate from manager-based Franka Pour

Use the previous release for `IsaacContrib-Franka-Pour`, its Python imports, version 12
reset files and existing PPO checkpoints. The new task uses the terms in [mdp.py](mdp.py)
and [reset.py](reset.py). Generate fresh starts with the [shared tool](#reuse-the-same-starts).
It cannot convert the old 14-phase files.

Train a new checkpoint before using `play` or resuming training. The actor still takes 84
inputs, but the critic now takes 85 instead of 86. The standard loader restores both networks.

The task loads both cups from the standard asset root. To use a local copy, replace
`ISAACLAB_FRANKA_POUR_CUPS_USD_PATH` with these overrides before creating the environment.
Changing only the paths preserves the source and receiver variants.

```python
cfg.scene.source_cup.spawn.usd_path = "/path/to/franka_pour_cups.usda"
cfg.scene.target_cup.spawn.usd_path = cfg.scene.source_cup.spawn.usd_path
```

## Starting states

Training generates 2,048 starts once at startup and shares them across all worlds.
No reset dataset download is required. Each of the eight stages in
[franka_env_cfg.py](config/franka/franka_env_cfg.py) contributes 256 starts by default.

- `reach`, `approach`, `align` and `close` start with the source cup on the table.
- `lift`, `carry`, `tip` and `pour` start with the cup in the gripper.

Each generator samples the arm joints and places the cups using forward kinematics.
Newton checks contacts without advancing physics. Proposals with more than 0.25 mm of
robot penetration into another link, the table or either cup are rejected. The tolerance
allows light contact at the fixed base and fingertips.

The adaptive sampler draws from the combined set during training. Training success
therefore includes starts partway through the task.

Every reset restores the joints, gripper targets, both cups and the stage's progress
goal. The refill event places the current particle lattice in the restored cup frame.
Only the resetting worlds clear their MPM history. A single commit applies both the arm and particle
writes before the progress term reads the hand pose. With the pinned Newton version, MDP2 checks for
sparse grid overflow between the physics graph and the reset graph.

### Reuse the same starts

To compare runs on identical starts, save an MDP2 reset file and load it with
`mdp.FromFile` in place of the generated starts. This example uses 128 worlds.

```bash
uv run python scripts/tools/generate_reset_states.py --task IsaacContrib-Franka-Pour-MDP2 \
    --num_envs 128 --out pour.pt physics=newton_mjwarp env.seed=42
```

Set the reset source as shown below. Playback preserves a configured file and samples
uniformly from **all** its starts, including any that begin with the cup in the gripper.

## Fill and delivery

The default fill of 0.70 of the source cavity produces 250 particles. Pass a fill fraction
in `(0, 1]` to `fill_bounds` and reserve at least as many grid cells per world as particles.
A full cup has 350 particles and exceeds the default budget of 256 cells. The delivery
target is the fraction in `(0, 1]` that must reach the receiver.

Edit the named groups in [franka_env_cfg.py](config/franka/franka_env_cfg.py) before
building the environment.

```python
import isaaclab_tasks_experimental  # Register experimental tasks.
from isaaclab_experimental.mdp2 import mdp
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_tasks_experimental.mdp2.pour.config.franka.franka_env_cfg import MPM_ENTRY, fill_bounds

cfg, _ = resolve_task_config("IsaacContrib-Franka-Pour-MDP2", None, overrides=[])
grid = cfg.scene.media.spawn
grid.lower, grid.upper = fill_bounds(0.8)
mpm = next(entry.solver_cfg for entry in cfg.sim.physics.solver_cfg.entries if entry.name == MPM_ENTRY)
mpm.max_active_cell_count = -1
mpm.max_active_cells_per_world = 512
cfg.task.commands.target.params["fraction"] = 0.80
cfg.task.rewards.action_rate.weight = -2e-4
cfg.task.quantities.failure.params["max_spill"] = 0.05
cfg.task.events.reset.params["source"] = mdp.FromFile("pour.pt")
```

## Learning signals

The robot filters seven arm deltas and one binary gripper command. The actor
reads 62 robot and task features and 22 media features. The critic also reads the
normalized time since the robot lost its grasp.
Particles still in the source cup never count as delivered.

Safe delivery earns +5. A safety failure, including spilling more than 10%, earns −1 and
takes precedence over delivery on the same step. Timeouts alone are neutral. Action
magnitude and rate each have a weight of −0.0001.

`Progress/task` measures successful transfers. The reset sampler tracks the last 50
`Curriculum/local_progress` outcomes per start, targeting 50% progress with a uniform
weight of 0.5. From the third control step, the policy earns local progress by safely
reaching the next milestone and advancing at least 0.08 from its measured start. Safe
delivery counts from the first step and is the only way to satisfy the final milestone.
Local progress affects sampling only.

## Particle simulation

The 15 mm grid and `particles_per_cell=2.0` target 7.5 mm particle spacing. The sparse grid
reserves 256 cells per world for the default fill. Each coupled substep runs one MPM step with `pic27` collider, `Q1` velocity and
`P0` strain bases. The hollow cup meshes contain the particles. The receiver's solid box
handles rigid contact.

With `proxy_relaxation=0.1`, the staggered proxy blends 10% of the new particle force
estimate with 90% of the previous one to keep a filled cup stable at rest. The sand has no
hardening, so both plastic volume change rates are zero to prevent overflow in unused history.
