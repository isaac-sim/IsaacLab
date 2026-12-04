---
name: isaaclab-migrating-2x-to-3x
description: Migrates Isaac Lab 2.x projects to Isaac Lab 3.0 by routing agents through the official migration guide, current source APIs, and focused compatibility checks. Use when users mention Isaac Lab 3.0 migration, 2.x projects, actuator collection changes, quaternion order changes, ProxyArray data access, backend migration, Isaac Sim extension imports, or visualization CLI changes.
audience: user
status: experimental
owners:
  - isaaclab-maintainers
---

# Migrating 2.x To 3.x

## When To Use

Use this skill when migrating a downstream Isaac Lab 2.x project to Isaac Lab 3.0 or diagnosing migration errors after an upgrade.

Do not copy migration tables into answers from memory. Read the official migration guide first, then inspect the current source or examples for the specific API involved.

## Workflow

1. Read the official migration guide in `docs/source/isaaclab/migrating.rst`.
2. Identify which migration area applies: installation, backend packages and presets, asset and actuator APIs,
   sensors, quaternion order, `ProxyArray`, RL entrypoints, visualizers and recording, importers, Isaac Sim
   extension enablement, or project-specific scripts.
3. Search the downstream project for old API symbols before editing.
4. Replace direct Kit extension imports with supported standalone APIs. Shared PhysX authoring helpers live in `isaaclab_ov.sim`; standalone URDF/MJCF converters use the `importers` extra. Kit extension enabling and custom `.kit` experiences are removed; consult the Kit-removal section of the current migration guide.
5. Apply the smallest focused migration change.
6. Run a targeted smoke test or import test with the selected backend dependencies; for example, `uv run --extra ovphysx --with pytest python -m pytest PATH_TO_TEST` for standalone PhysX. Use `launch_simulation` or `launch_test_simulation` for the runtime lifecycle.
7. If the official docs are missing a recurring migration issue, update `docs/source/isaaclab/migrating.rst` instead of expanding this skill with standalone documentation.

## Validation

Use this feedback loop:

```bash
uv run --with pytest python -m pytest PATH_TO_DOWNSTREAM_TEST
```

For quaternion migrations, use the repository quaternion tooling documented in the official migration guide.

For skill changes, run:

```bash
uv run --no-project python tools/skills/cli.py check
```

## Maintenance

Keep this skill synchronized with `docs/source/isaaclab/migrating.rst`, `docs/source/isaaclab/installation.rst`, `source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py`, and the uv-based `train` and `play` entry points. If code changes invalidate migration guidance, update the official migration document first and keep this skill as a router plus checklist.

## References

- [Reference](reference.md)
- [Supplemental checks](supplemental-checks.md)
- [Examples](examples.md)
- [Evaluations](evaluations.md)
- [Official migration guide](../../../docs/source/isaaclab/migrating.rst)
- [RSL-RL configuration](../../../source/isaaclab_rl/isaaclab_rl/rsl_rl/rl_cfg.py)
- [RSL-RL training entry point](../../../source/isaaclab_rl/isaaclab_rl/entrypoints/backends/train_rsl_rl.py)
