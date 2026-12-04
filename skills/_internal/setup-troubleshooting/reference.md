<!--
Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
All rights reserved.

SPDX-License-Identifier: Apache-2.0
-->

# Setup Troubleshooting Reference

## Contents

- Install path routing
- Minimal verification
- Common failure routing
- Escalation checklist

## Install Path Routing

Ask which install path the user is following before prescribing commands. For a new full-feature Isaac Sim setup, route to the automatic uv guide first.

| User context | First reference |
| --- | --- |
| Source checkout | `docs/source/isaaclab/installation.rst` |
| uv-managed environment | `docs/source/isaaclab/quickstart.rst` and `docs/source/isaaclab/installation.rst` |
| Pip package | `docs/source/isaaclab/installation.rst` |
| Isaac Lab pip package | `docs/source/isaaclab/installation.rst` |
| Binary package | `docs/source/isaaclab/installation.rst` |
| Cloud setup | `docs/source/features/cloud_deployment.rst` |
| Legacy installer or setup without Isaac Sim | `docs/source/isaaclab/installation.rst` |
| Newton setup | `docs/source/isaaclab/installation.rst` and `docs/source/concepts/physics_backends.rst` |
| PhysX setup | `docs/source/isaaclab/installation.rst` and `docs/source/concepts/physics_backends.rst` |
| OvPhysX setup | `docs/source/isaaclab/installation.rst` and `docs/source/concepts/physics_backends.rst` |

## Minimal Verification

Use the smallest command that exercises the failing layer:

```bash
uv run python -c "import isaaclab; print('ok')"
```

For task import and stepping:

```bash
uv run python scripts/environments/random_agent.py --task Isaac-Cartpole --num_envs 4
```

For training entry points:

```bash
uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --max_iterations 1
```

## Common Failure Routing

| Symptom | First check |
| --- | --- |
| Import fails | Active Python environment and Isaac Lab checkout |
| `isaaclab_tasks` import fails | Run through `uv run python` from the intended Isaac Lab checkout, then confirm the source packages or external task package are installed with the intended `uv pip` environment |
| App launch fails | Isaac Sim, display, driver, and launcher docs |
| Task registration fails | Gym registration and task package import |
| Backend preset fails | `uv run python scripts/environments/list_envs.py --show_presets` |
| Camera or renderer fails | Renderer selection and sensor docs |
| `LIVESTREAM=1`/`2` fails with `NVST_R_BUSY` or `NVST_R_INTERNAL_ERROR` | Livestreaming and WebRTC section of `docs/source/refs/troubleshooting.rst` (stale process still bound to TCP port 49100) |
| Training starts but shapes fail | Environment reset/step smoke test before runner |
| Simulation or training throughput is poor | Performance troubleshooting, then Nsight Systems profiling |

## Escalation Checklist

Before suggesting broad reinstall steps:

1. Capture the exact command and traceback.
2. Confirm the install path and Python executable.
3. Run a minimal import check.
4. Run a small random-agent task check.
5. Check `docs/source/refs/troubleshooting.rst`.
6. Escalate only after the documented checks do not match the failure.
