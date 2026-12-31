# CI Workflows

`schedule:` triggers run only from the repository's current default branch.
A scheduled workflow YAML must live on that branch for its cron to register.
A `workflow_dispatch:` workflow must also exist on the default branch,
although manual dispatch can select another branch or tag. `pull_request:`
and `push:` triggers use the event branch normally.

## Installation coverage

Installation checks use the environments already prepared by Docker + Tests,
ARM CI, Windows CI, and Base Docker Image. Build PIP Wheel checks workspace
lock consistency and unlocked dependency resolution, dry-runs wheel extras
resolution on Linux x86_64, Linux aarch64 and Windows, and installs the
built base wheel into a fresh environment outside the checkout. It reuses the
installation suite's import, CLI, and packaged-resource
probe on a Linux CPU runner. There is no separate Installation Tests workflow.

This removes three GPU-runner jobs and their repeated fresh environments and
wheel builds, at the cost of one base-wheel install in the existing CPU wheel job.
The cross-platform dry runs only resolve dependencies. Fresh ARM and Windows
wheel installs, minimal workspace installs and training from an installed wheel
are outside this job. Architecture jobs retain runtime and training coverage.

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

## Test selection

- Newton and OvPhysX/OVRTX suites run directly. The external Isaac Sim pipeline can select the
  `pytest.mark.isaacsim_ci` subset with `ISAACSIM_CI_SHORT`.
- Linux package, multi-GPU and ARM tests use `Dockerfile.base`. On DGX Spark, `arm_ci` and the Cartpole smoke tests share one locally built ARM64 image.
- `Build cuRobo Docker Image` uses the same Ubuntu parent and compiles cuRobo against the locked Torch wheels. `test-curobo` runs the Newton-backed Franka planner suite (`test_curobo_planner_franka.py`) in that image.
- Two `isaaclab_tasks` runners split the package files. The third runs the memory-intensive contributed pick-and-place scenes. `test-contrib-environments` covers the remaining contributed tasks, video recording and G1 LeRobot conversion. All four use `continue-on-error: true`. MP4 conversion stays in a blocking job.
- `isaaclab_assets` runs the small packages, including RL and MP4 conversion. `isaaclab_newton` also runs the visualizer, rendering architecture and golden-image helper tests. Each file runs in its own process. Required package checks report the result of their combined job.
- Windows CI syncs standalone `importers`, `ov`, and `newton-neural` and runs the standalone Cartpole smoke pairings.
- The `*_kitless*` test files and internal `kitless` test job, test-subset, and OVRTX cache names remain until follow-up cleanup changes.
- `base-docker.yml` reuses a clean FFmpeg/libav report only for the same image, scanner, decoder and rules. Trivy caches layer analysis separately. Relevant pushes to `main` populate both caches for subsequent PRs.
- Each selected PR still validates the current checkout against the image and evaluates the license policy against fresh parent and dependency reports.
- `main` and new release branches publish the `base` image. The 3.0 and 3.1 release branches publish their Isaac Sim image and, with a `-kitless` tag suffix, their standalone image.

Temporary minimal `if: false` stubs remain only for retired checks still listed in repository ruleset `16056339`:

- `standalone demos (headless, Kit)` (`test-standalone-demos-kit` in `.github/workflows/build.yaml`)
- `isaaclab_physx` (`test-isaaclab-isaacsim` in `.github/workflows/build.yaml`)
- `rendering-correctness` (`test-rendering-correctness` in `.github/workflows/build.yaml`)
- `Multi-GPU training smoke (Kit)` (`test-multi-gpu-smoke-kit` in `.github/workflows/test-multi-gpu-pytest.yaml`)

Delete those stubs once their check names are removed from repository ruleset `16056339`.

## Dependency licenses

Both license jobs run `tools/check_licenses.py`. Pass a pip-licenses JSON report for Python or
a Trivy image report with `--base <parent-report.json>` for Docker. The Docker check compares
package type, name, version and license before excluding a finding inherited from the parent image.

In [license-exceptions.json](license-exceptions.json), group packages only when every reviewed
field is identical. Omitted package types mean Python. A null license matches any license for
the named packages. Docker also checks usage, interaction and linkage for reviewed exceptions.
