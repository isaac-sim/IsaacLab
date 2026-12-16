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
- `Build cuRobo Docker Image` and `test-curobo` run the Newton-backed cuRobo motion-planning suite (`test_curobo_planner_franka.py`).
- `test-contrib-environments` (`continue-on-error: true`) runs contributed-environment smoke coverage (`test_contrib_environments_kitless.py`) and Newton video-output coverage (`test_video_recording.py`), `warm-warp-cache` includes `test_environment_determinism.py`, and `isaaclab_visualizers` runs rendering-architecture and golden-image helper tests alongside the standalone visualizer suite.
- Windows CI syncs standalone `importers`, `ov`, and `newton-neural` and runs the standalone Cartpole smoke pairings.
- The `*_kitless*` test files and internal `kitless` job, container, test-subset, and cache names remain until follow-up cleanup changes.
- Linux package jobs in `.github/workflows/build.yaml` and every job in `.github/workflows/test-multi-gpu-pytest.yaml` run in the kit-less image, the default of the Docker CI actions, which `Build Base Docker Image` builds under the name repository ruleset `16056339` still requires. The cuRobo image and ARM test workflow still use Isaac Sim. The default branch publishes only the `kitless` image; release branches publish both.

Temporary minimal `if: false` stubs remain only for retired checks still listed in repository ruleset `16056339`:

- `standalone demos (headless, Kit)` (`test-standalone-demos-kit` in `.github/workflows/build.yaml`)
- `isaaclab_physx` (`test-isaaclab-isaacsim` in `.github/workflows/build.yaml`)
- `rendering-correctness` (`test-rendering-correctness` in `.github/workflows/build.yaml`)
- `Multi-GPU training smoke (Kit)` (`test-multi-gpu-smoke-kit` in `.github/workflows/test-multi-gpu-pytest.yaml`)

Delete those stubs once their check names are removed from repository ruleset `16056339`.

## Distribution license checks

[`license-check.yaml`](license-check.yaml) checks Python dependencies, including the standalone
`importers` extra, and runs independent Docker checks. For `linux/amd64` and `linux/arm64` it
builds the final `Dockerfile.kitless` image from the checked-out revision with the
[publisher's build arguments](publish-images.yaml). The CI image cache is not a distribution
artifact: it can reuse another revision's source and includes a test-only pytest layer.

Trivy must report both OS and Python packages and their licenses. The entire NVIDIA Ubuntu
24.04 runtime is in scope; no Ubuntu findings are subtracted. Standalone FFmpeg executables and
`imageio_ffmpeg` must remain opt-in. Each `docker-license-reports-kitless-linux-<arch>` artifact
includes the revision, platform, image ID, Trivy report, FFmpeg inspection and policy summary.
For a violation, review the reported package, version and license with the license
maintainers before adding a package-specific [exception](license-exceptions.json).
Record the reported license and any selected alternative, usage, interaction and applicable
linkage or relinking details.

Until `Dockerfile.base` is retired, `Docker Dependency Licenses Check` also builds or fetches
that image on amd64, runs `docker/test/test_image_invariants.py` before a fresh ECR push,
and checks for standalone FFmpeg. Only this check subtracts matching package, version and
license findings from the pinned Isaac Sim baseline. Its reports remain in `docker-license-reports`.
