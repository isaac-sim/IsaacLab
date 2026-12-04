# CI Workflows

`schedule:` triggers run only from the repository's current default branch.
A scheduled workflow YAML must live on that branch for its cron to register.
A `workflow_dispatch:` workflow must also exist on the default branch,
although manual dispatch can select another branch or tag. `pull_request:`
and `push:` triggers use the event branch normally.

## Installation coverage

Installation checks use the environments already prepared by Docker + Tests,
ARM CI, Windows CI, and Kit-less Docker Image. Build PIP Wheel checks workspace
lock consistency and unlocked dependency resolution, dry-runs wheel extras
resolution (including Isaac Sim on Windows and Linux aarch64), and installs the
built base wheel into a fresh environment outside the checkout. It reuses the
installation suite's import, CLI, and packaged-resource
probe on a Linux CPU runner. There is no separate Installation Tests workflow.

This removes three GPU-runner jobs and their repeated fresh environments and
wheel builds, at the cost of one base-wheel install in the existing CPU wheel job.
It deliberately drops automatic validation of fresh ARM/Windows wheel installs,
fresh Isaac Sim wheel installs, minimal workspace installs, and training from an
installed wheel. Existing architecture jobs retain runtime and training coverage.

The isolated installation suite remains available for packaging and release work:

```bash
uv run --no-project --with pytest python tools/run_install_ci.py docker --build-wheel --gpu
```

For native runs and narrower selections, see the
[installation test instructions](../../source/isaaclab/test/install_ci/README.md).
The architecture jobs still run the Cartpole probes from that directory in their
prepared environments, so keep the suite out of the general test orchestrator.

When retiring the workflow, remove `Installation Tests (x86)`,
`Installation Tests (ARM)`, and `Installation Tests (Windows)` from any required
status-check rules that reference them.

## Kit-less CI on `main`

Kit-based tests and CI jobs are disabled on `main` so pull requests and
post-merge pipelines run without Omniverse Kit startup overhead:

- `tools/conftest.py` (with `TEST_SKIP_KIT=true` in CI) and multi-GPU shard
  discovery skip test files identified by `tools/test_settings.py:requires_kit_runtime`
  (`isaaclab_isaacsim`, `AppLauncher` / `SimulationApp` / `KitLauncher`,
  default-runtime `launch_test_simulation()`, `omni` / `carb` imports, and
  Kit subprocess smoke tests).
- Dedicated Kit jobs (`Build cuRobo Docker Image`, `standalone demos (headless, Kit)`,
  `isaaclab_physx`, `test-curobo`, `record-video`, and
  `Multi-GPU training smoke (Kit)`) are gated off (`if: false`) so required
  branch-protection status checks resolve as `skipped` without provisioning GPU
  runners.
- Windows CI syncs standalone `importers`, `ov`, and `newton-neural` without the
  `isaacsim` extra and skips `isaacsim_*` Cartpole smoke pairings.
- `Nightly Isaac Sim Image Update`, `Latest Released Isaac Sim Compatibility`,
  and `Multi-GPU Training Tests` remain manual (`workflow_dispatch`) only, and
  `Publish Docker Images` skips the Isaac Sim `base` image on the default branch.

When deleting the disabled stub jobs from `.github/workflows/build.yaml` and
`.github/workflows/test-multi-gpu-pytest.yaml`, first remove
`Build cuRobo Docker Image`, `standalone demos (headless, Kit)`,
`isaaclab_physx`, `test-curobo`, and `Multi-GPU training smoke (Kit)` from the
`main/develop` required status-check ruleset.
