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

## Kit-based test removal on `main`

Omniverse Kit-only tests, orphan fixtures, Kit golden assets, Isaac Sim-only workflows, and Kit shader-cache plumbing have been removed on `main`:

- Standalone Newton and OvPhysX/OVRTX suites run directly without runtime AST classification (`requires_kit_runtime` / `TEST_SKIP_KIT`). `ISAACSIM_CI_SHORT` / `pytest.mark.isaacsim_ci` remains in `tools/conftest.py` for Isaac Sim's external CI pipeline.
- Linux package, multi-GPU and ARM tests use `Dockerfile.kitless`. On DGX Spark, `arm_ci` and the Cartpole smoke tests share one locally built ARM64 image.
- `Build cuRobo Docker Image` uses the same Ubuntu parent and compiles cuRobo against the locked Torch wheels. `test-curobo` runs the Newton-backed Franka planner suite (`test_curobo_planner_franka.py`) in that image.
- `test-contrib-environments` (`continue-on-error: true`) runs contributed-environment smoke tests (`test_contrib_environments_kitless.py`), Newton video recording (`test_video_recording.py`) and G1 LeRobot H.264 conversion (`test_convert_dataset.py`), `warm-warp-cache` includes `test_environment_determinism.py`, and `isaaclab_visualizers` runs rendering-architecture and golden-image helper tests alongside the standalone visualizer suite.
- Windows CI syncs standalone `importers`, `ov`, and `newton-neural` and runs the standalone Cartpole smoke pairings.
- The `*_kitless*` test files and internal `kitless` job, container, test-subset, and cache names remain until follow-up cleanup changes.
- `Build Base Docker Image` retains its required check name but builds `kitless`. `Docker Dependency Licenses Check` now lives in `kitless-docker.yml` and scans the kit-less image; `Build Kit-less Docker Image` scans it for FFmpeg/libav on every run, including cache hits. `license-check.yaml` keeps a path-filtered `Isaac Sim Base Image Invariants` job that builds `Dockerfile.base` and runs its image invariants.
- `main` publishes only the `kitless` image. Release branches publish both `kitless` and `base`.

Temporary minimal `if: false` stubs remain only for retired checks still listed in repository ruleset `16056339`:

- `standalone demos (headless, Kit)` (`test-standalone-demos-kit` in `.github/workflows/build.yaml`)
- `isaaclab_physx` (`test-isaaclab-isaacsim` in `.github/workflows/build.yaml`)
- `rendering-correctness` (`test-rendering-correctness` in `.github/workflows/build.yaml`)
- `Multi-GPU training smoke (Kit)` (`test-multi-gpu-smoke-kit` in `.github/workflows/test-multi-gpu-pytest.yaml`)

Delete those stubs once their check names are removed from repository ruleset `16056339`.
