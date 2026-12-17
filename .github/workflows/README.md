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
- Linux package jobs in `.github/workflows/build.yaml` and every job in `.github/workflows/test-multi-gpu-pytest.yaml` run in the kit-less image, the default of the Docker CI actions, which `Build Base Docker Image` builds under the name repository ruleset `16056339` still requires. The cuRobo image, ARM CI, and the Docker license check stay on Isaac Sim; the license check, as the only x86 build of `Dockerfile.base`, also runs its image invariants. The default branch publishes only the `kitless` image; release branches publish both. Retiring public `base` / `kitless` image and Compose-profile naming is tracked as a separate follow-up change.

Temporary minimal `if: false` stubs remain only for retired checks still listed in repository ruleset `16056339`:

- `standalone demos (headless, Kit)` (`test-standalone-demos-kit` in `.github/workflows/build.yaml`)
- `isaaclab_physx` (`test-isaaclab-isaacsim` in `.github/workflows/build.yaml`)
- `rendering-correctness` (`test-rendering-correctness` in `.github/workflows/build.yaml`)
- `Multi-GPU training smoke (Kit)` (`test-multi-gpu-smoke-kit` in `.github/workflows/test-multi-gpu-pytest.yaml`)

Delete those stubs once their check names are removed from repository ruleset `16056339`.

## Release backport conflict resolution

`backport-release-3.0.yml` runs clean, exact backports directly and opens inferred resolutions as drafts.
Set the repository variable `BACKPORT_RUNNER` to an approved Linux runner label when the inference
endpoint requires a fixed or allowlisted egress address. The default is `ubuntu-latest`; its public
outbound addresses may not have access. An HTML HTTP 403 from the gateway needs an access-path
check before changing the API key or model. Do not assume a self-hosted runner is already allowed.

The resolver sends the source commit message, full patch, and the source/release versions of each
conflicted file to the configured NVIDIA models. Models return replacements for numbered conflict
blocks. The script preserves all text outside those blocks, compiles Python without executing it, and rejects removal
of release test definitions unless the source patch explicitly removes them. Invalid proposals get one
repair attempt with validation feedback before falling back to the next model. An empty resolutions
array requests manual resolution and immediately stops inference without repair or fallback. Add/delete and other
structural conflicts stop for manual resolution. These checks do not prove semantic equivalence or
prevent disabling test bodies; review the draft's adaptations and wait for behavioral CI.

Run the resolver's standalone regressions without simulator dependencies:

```bash
uv run --no-project --with pytest python -m pytest --noconftest .github/scripts/test_resolve_backport_conflicts.py
```
