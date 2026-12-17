# Franka Pour with MDP2

`Isaac-Pour-Franka-MDP2` trains a Franka arm to grasp a filled cup and pour at least 70% of its
particles into a receiver within 12 seconds. The coupled Newton scene runs the arm and cups in
MJWarp and the granular material in implicit MPM. Use a CUDA device.

## Run

From the repository root, start a short training check with eight worlds.

```bash
uv run isaaclab train --task Isaac-Pour-Franka-MDP2 --num_envs 8 --device cuda:0 \
    --seed 42 --max_iterations 2 physics=newton_mjwarp
```

The default PPO schedule is 3,000 updates. The 32-GPU run used 768 worlds per GPU,
96 steps per rollout, seed 42 and `--max_iterations 6000`. Adjust the number of worlds
to fit GPU memory. Play samples the dataset uniformly in one world.

```bash
uv run isaaclab play --task Isaac-Pour-Franka-MDP2 --checkpoint /path/to/model.pt \
    --device cuda:0 --viz newton
```

The task downloads and validates the same 20,000 rigid starts as
[Franka Pour](../../../../isaaclab_tasks/isaaclab_tasks/contrib/franka_pour/README.md).
To use a locally generated dataset, append
`env.task.events.reset.params.source.path=datasets/franka_pour/reset_dataset.pt`.

## Particle simulation

The MDP2 scene uses 15 mm voxels, `particles_per_cell=2.0` and one MPM step per coupled
substep. This places 250 particles in the source cup at the same fill height as the original
task, which uses 468 particles and two MPM steps. The sparse grid reserves 256 cells per
world for the default MDP2 fill. Capacity is recomputed from the particle count at startup.

Both tasks use the `pic27` collider basis, `Q1` velocity basis and `P0` strain basis.
The staggered proxy blends 10% of the new particle force with 90% of the previous estimate
to keep a filled cup stable at rest. The sand has no hardening, so both plastic volume
change rates are zero to prevent overflow in the unused history.

## Edit the task

The named groups in [franka_env_cfg.py](config/franka/franka_env_cfg.py) can be edited before
building the environment. For example, adjust the target, action cost or spill limit.

```python
from isaaclab_tasks.utils import resolve_task_config
import isaaclab_tasks_experimental  # Register experimental tasks.

cfg, _ = resolve_task_config("Isaac-Pour-Franka-MDP2", None, overrides=[])
cfg.task.commands.target.params["fraction"] = 0.80
cfg.task.rewards.action_rate.weight = -2e-4
cfg.task.quantities.failure.params["max_spill"] = 0.05
```

The eight commands are seven filtered arm deltas and a filtered binary gripper command.
The actor reads the 62 policy and 22 media columns in the original order. The critic also
reads two dwell values. Each step computes source, receiver, spilled and airborne fractions
from live particles. Particles still inside the source never count as delivered.

Safe transfer earns +5. A safety failure earns −1 even if the transfer threshold is reached
on the same step. A timeout alone is neutral. Action magnitude and rate incur small costs.

## Reset curriculum

The MDP2 reset event restores joints, finger preload and both cups. A second event transforms
one shared particle lattice into the restored source frame. Resetting a world clears its MPM
history and leaves continuing worlds in motion.

`Curriculum/local_progress` records whether the policy safely reached the next milestone and
advanced at least 0.08 from its measured start, or completed the pour. Only a real transfer
satisfies the last milestone. `Progress/task` measures successful transfers.

The MDP2 sampler scores each start by its last 50 local outcomes, targeting 50% progress.
Its uniform weight of 0.5 adds a floor to the sampling weights. The original
`IsaacContrib-Franka-Pour` task keeps its exact 50% shuffled cyclic replay schedule.
