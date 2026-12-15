# Training Franka stacking

Run from the repository root. These commands use Newton MJWarp and, for the camera, Newton OptiX.
The camera task defaults to PPO **refinement**. Starting it without a checkpoint trains a random actor
with the refinement learning rate. Use the distillation agent for the first two camera stages.

## Train the state teacher

```bash
uv run isaaclab train --task Isaac-Stack-Cube-Franka-MDP2 --seed 0 physics=newton_mjwarp
```

Check that the teacher stacks from table starts in play mode before distilling it.
Training success includes partially assembled towers, and some runs plateau without learning the full task.
Replace the checkpoint paths below with the files printed by the corresponding runs.

```bash
teacher=/path/to/state/model.pt
uv run isaaclab play --task Isaac-Stack-Cube-Franka-MDP2 --checkpoint "$teacher" physics=newton_mjwarp
```

## Distill the camera policy

Warm up for 1,000 updates on one-control-step episodes. The 0.02 second override applies only to this run.
Continue the student for 5,000 updates on the default ten-second episodes.

```bash
camera=Isaac-Stack-Cube-Franka-Camera-MDP2
uv run isaaclab train --task "$camera" --agent distillation --seed 1 --checkpoint "$teacher" \
    --max_iterations 1000 physics=newton_mjwarp renderer=newton_optix env.task.terminations.time_out.episode_length_s=0.02

warm=/path/to/warm/model_999.pt
uv run isaaclab train --task "$camera" --agent distillation --seed 1 --checkpoint "$warm" \
    --max_iterations 5000 physics=newton_mjwarp renderer=newton_optix
```

## Refine with PPO

Distillation saves a deterministic student. PPO needs a stochastic actor and a critic.
Use the student's weights, initialize the action standard deviation to 0.1, and copy the state teacher's
critic. Run this once in the same shell using the full-episode student checkpoint.

```bash
student=/path/to/full/model_5999.pt
uv run python - "$teacher" "$student" <<'PY'
import sys
import torch

teacher, student = [torch.load(path, map_location="cpu", weights_only=False) for path in sys.argv[1:]]
actor = student["student_state_dict"]
actor["distribution.std_param"] = torch.full_like(teacher["actor_state_dict"]["distribution.std_param"], 0.1)
torch.save(
    {"actor_state_dict": actor, "critic_state_dict": teacher["critic_state_dict"], "iter": 0, "infos": None},
    "camera_ppo_init.pt",
)
PY

uv run isaaclab train --task "$camera" --seed 1 --checkpoint camera_ppo_init.pt \
    --no-resume_optimizer_state physics=newton_mjwarp renderer=newton_optix
```

The default PPO run adds 2,000 updates. Use the resulting PPO checkpoint for playback.
For a student checkpoint before refinement, add `--agent distillation` to the play command.
