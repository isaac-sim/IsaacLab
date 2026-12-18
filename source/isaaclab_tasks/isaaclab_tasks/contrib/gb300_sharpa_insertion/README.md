# Sharpa RJ45

Non-RL manager-based environment with a Rizon 4s / Sharpa hand, two sockets,
a spring-clip connector and a VBD cable. One end is fixed; the loose end starts
physically grasped. The example inserts, releases, regrasps, presses the clip and
extracts in one continuous simulation.
NewtonGL shows one full-detail GB300 rack. Newton RTX composes the full
data-center USD and eight foreground racks through USD-only scene cloning;
this scenery adds no physics bodies or colliders. Cinematic overlays remain local.

```bash
uv run isaaclab example sharpa-rj45
uv run --extra ovrtx isaaclab example sharpa-rj45 --viz newton
uv run --extra video isaaclab example sharpa-rj45 --video
```

The example supplies absolute palm/finger targets through Isaac Lab's Newton IK
and action manager. Native hydroelastic hand–housing/clip contact is enabled;
the VBD endpoint follows the measured plug without cable force feedback.
Dynamics and collision detection run at 480 Hz with four VBD iterations. The
native IK solve is CUDA-captured; the scripted state machine still reads measured state on the CPU.
The scripted example uses manual resets. See [Learn pickup and insertion](#learn-pickup-and-insertion) for PPO.

## Requirements

- Visuals: `Environments/RizonSharpaRJ45` on the standard Isaac Lab asset server. Set
  `ISAACLAB_SHARPA_RJ45_VISUAL_ROOT` to an alternate bundle root.
- Robot: `Robots/Rizon4sSharpa` in the same bundle, loaded through the native USD resolver by default.
  Set `ISAACLAB_FABRICS_SIM_RIZON_SHARPA_ROOT` to a local USD bundle with its complete textures
  for offline use. Explicit local bundles retain the revision and integrity checks in `assets.py`.
- Connector: Newton's canonical `rj45_plug.usd`; set `ISAACLAB_RJ45_PLUG_USD`
  if it is absent from the installation. The resolver reports its pinned download URL.
- The prerequisite [Newton dependency update](https://github.com/isaac-sim/IsaacLab/pull/8524) includes the merged
  [contact-gain fix](https://github.com/newton-physics/newton/pull/4649) and matching
  MuJoCo/MJWarp 3.15. No private Newton patch or `PYTHONPATH` override is needed.

`--video` uses the standard recorder. `--failure_tail_s 8` keeps recording after
a controller fault without bypassing its guards. No robot/plug teleport, grasp
attachment or handoff reset is used.

## Learn pickup and insertion

`IsaacContrib-RJ45-Pickup-Rizon-Sharpa` reuses the workcell, finger position
targets and palm IK. It uses the standard RSL-RL runner on a CUDA GPU. From
the repository root, run a short training check and score the resulting checkpoint.

```bash
task=IsaacContrib-RJ45-Pickup-Rizon-Sharpa
uv run isaaclab train --task "$task" --visualizer none --num_envs 12 --max_iterations 2
uv run isaaclab play --task "$task" --visualizer none --num_envs 12 --evaluate
```

Omit `--max_iterations 2` for the full PPO run. Use `--checkpoint` to select
a specific checkpoint. The short check only verifies the training loop.

The task settles the cable under gravity with the arm parked, then aligns the
open hand with the resting plug. The 40 mm terminal follows the plug rigidly.
The first exterior rod joint returns force and torque to the plug. MJWarp
handles the hand, housing, spring clip and socket contacts. VBD handles the
jacket. Each 30 Hz policy action spans four physics ticks of 16 substeps each.

Twelve worlds cover three port pairs and four relative bend and twist scales
(0.8, 0.9, 1.0 and 1.2). These are simulation parameters. For training, use a
multiple of 12 to balance the materials and allow port resampling on reset.
Each world keeps its material throughout the run.

During initialization a reference controller generates intermediate states in
the same simulation. Success-guided sampling uses recent outcomes to select
a phase. Resets restore the robot, clip, rod poses and velocities and controller
state. Playback starts from the open hand and skips the intermediate states.

PPO controls approach speed, lateral aim, wrist corrections, grip and carry
rate. The policy observes simulator state including clip margins and plug pose.
Full episodes require a measured lift, transport, latch capture and release.
The plug must remain within 3 mm and 0.08 rad of the target with open fingers
for 15 consecutive actions (0.5 s). Use the first-episode success fraction
from `--evaluate` to distinguish full pickups from shorter training starts.
