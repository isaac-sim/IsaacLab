# Franka Pour with MDP2

In `Isaac-Pour-Franka-MDP2`, a Franka arm has 12 seconds to grasp a cup and pour at least
70% of its particles into a receiver. Newton couples the arm and cups in MJWarp to granular
material in implicit MPM. Use a CUDA device.

## Train and play

Run a two-update PPO check from the repository root.

```bash
uv run isaaclab train --rl_library rsl_rl --task Isaac-Pour-Franka-MDP2 \
    --num_envs 8 --device cuda:0 --seed 42 --max_iterations 2 physics=newton_mjwarp
```

Omit `--max_iterations` for the default 3,000 updates. Scale `--num_envs` to GPU memory.
Playback samples uniformly from 32 `reach` starts in one world. The cup starts on the
table, so the policy must perform the full task.

```bash
uv run isaaclab play --rl_library rsl_rl --task Isaac-Pour-Franka-MDP2 \
    --checkpoint /path/to/model.pt --device cuda:0 --viz newton
```

## Starting states

Training generates 2,048 starts once at startup and shares them across all worlds.
No reset dataset download is required. Each of the eight stages in
[reset_cfg.py](config/franka/reset_cfg.py) contributes 256 starts by default.

- `reach`, `approach`, `align` and `close` start with the source cup on the table.
- `lift`, `carry`, `tip` and `pour` start with the cup in the gripper.

Each generator samples the arm joints, places the cups using forward kinematics and
rejects invalid placements. The adaptive sampler draws from the combined set during
training. A training success rate therefore includes starts partway through the task.

Every reset restores the joints, gripper targets, both cups and the stage's progress
goal. The refill event places the current particle lattice in the restored cup frame.
Only the resetting worlds clear their MPM history.

### Reuse the same starts

To compare runs on identical starts, save an MDP2 reset file and pass its path to
training or playback. This example uses 128 worlds to generate 20,000 shared starts.
The `source.num_states` setting controls the total across all stages.

```bash
uv run python scripts/tools/generate_reset_states.py --task Isaac-Pour-Franka-MDP2 \
    --num_envs 128 --out pour.pt physics=newton_mjwarp env.seed=42 env.task.events.reset.params.source.num_states=20000
uv run isaaclab train --rl_library rsl_rl --task Isaac-Pour-Franka-MDP2 \
    --num_envs 8 --device cuda:0 env.task.events.reset.params.source.path=pour.pt
```

A file takes precedence over generation. Playback samples uniformly from **all** starts
in the file, which can include cups already in the gripper. Relative input paths resolve
from the Isaac Lab root. To verify the file, also set
`env.task.events.reset.params.source.sha256` to its SHA-256 digest (for example,
the first field of `sha256sum pour.pt`). Omit both overrides to generate fresh starts.

To override the cup or robot USD, set `ISAACLAB_FRANKA_POUR_CUPS_USD_PATH` or
`ISAACLAB_FRANKA_POUR_ROBOT_USD_PATH` to a compatible local file.

## Fill and delivery

`env.source_fill_level` sets the fill height as a fraction of the source cavity. The task
rounds it to complete layers. The default of 0.70 produces 250 particles. The delivery target
sets the fraction that must reach the receiver. Both fractions must lie in `(0, 1]`.
For a half-full cup and 80% delivery, append
`env.source_fill_level=0.50 env.task.commands.target.params.fraction=0.80` to the training command.

Edit the named groups in [franka_env_cfg.py](config/franka/franka_env_cfg.py) before
building the environment.

```python
import isaaclab_tasks_experimental  # Register experimental tasks.
from isaaclab_tasks.utils import resolve_task_config

cfg, _ = resolve_task_config("Isaac-Pour-Franka-MDP2", None, overrides=[])
cfg.task.commands.target.params["fraction"] = 0.80
cfg.task.rewards.action_rate.weight = -2e-4
cfg.task.quantities.failure.params["max_spill"] = 0.05
```

## Learning signals

The robot filters seven arm deltas and one binary gripper command. The actor
reads 62 robot and task features and 22 media features. The critic adds two dwell values.
Particles still in the source cup never count as delivered.

Safe delivery earns +5. A safety failure, including spilling more than 10%, earns −1 and
takes precedence over delivery on the same step. Timeouts alone are neutral. Action
magnitude and rate each have a weight of −0.0001.

`Progress/task` measures successful transfers. The reset sampler tracks the last 50
`Curriculum/local_progress` outcomes per start, targeting 50% progress with a uniform
weight of 0.5. The policy earns local progress by safely crossing the next milestone and
advancing at least 0.08 from its measured start, or by completing the pour. Only delivery
satisfies the final milestone. Local progress affects sampling only.

## Particle simulation

The 15 mm grid and `particles_per_cell=2.0` target 7.5 mm particle spacing. The sparse grid
reserves 256 cells per world for the default fill. Capacity follows the particle count at
startup. Each coupled substep runs one MPM step with `pic27` collider, `Q1` velocity and
`P0` strain bases. The hollow cup meshes contain the particles. The receiver's solid box
handles rigid contact.

With `proxy_relaxation=0.1`, the staggered proxy blends 10% of the new particle force
estimate with 90% of the previous one to keep a filled cup stable at rest. The sand has no
hardening, so both plastic volume change rates are zero to prevent overflow in unused history.
