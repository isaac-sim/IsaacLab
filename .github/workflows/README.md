# CI Workflows

## Test tiers

Every test is in one of four tiers, chosen by marker (registered in the root `pyproject.toml`):

| Tier | Marker | Where it runs | Gate check |
|---|---|---|---|
| PR gate | `@pytest.mark.pr` | `pr-gate.yaml`, every PR and merge group, one pytest process per job | `CI Gate` |
| PR | none | `build.yaml` (Docker + Tests) on every PR and merge group, ~2 min shards | `Full Suite Gate` |
| Post-merge | `@pytest.mark.postmerge` | `build.yaml` on every push to `main`/`develop`/`release/**`, ~2 min shards; the rendering jobs run their `.github/test-subsets/postmerge-rendering.toml` subsets | none (the push run fails) |
| Nightly | `@pytest.mark.nightly` | `build.yaml` on its nightly schedule, ~2 min shards; every benchmark | none (detect only) |

The PR gate has two jobs: a hosted CPU job (`uv sync --extra test`, no Docker, no CUDA) runs `pr and not gpu`,
and a self-hosted GPU job (native uv environment, Warp cache restored read-only) runs `pr and gpu`. Mark a PR
test `@pytest.mark.gpu` when it needs CUDA, Isaac Sim or an extra beyond `test`; rows parametrized on a `cuda`
device get the marker automatically. Both jobs fail on any skipped test, and `CI Gate` fails if a test that
`pr and not gpu` selects on a CUDA host did not run on the CPU job. A module that holds `pr` tests must not launch a
simulator at import; modules without `pytest.mark.pr` are never imported by the gate (root `conftest.py`).

Shards are balanced by the measured per-file times in `tools/test_durations.json`; a long file is split into chunks
of its tests across shards. Each shard uploads `test-durations.json` with its results; fold a run's files back in with
`python tools/update_test_durations.py <files>` when the shards drift apart. A failure in the post-merge or nightly
tier fails that workflow run on the branch, which notifies its author and shows on the branch's commit status.

Locally: `pytest -m pr source scripts` (add `-m "pr and not gpu"` on a machine without CUDA), and
`CI_MARKER="not nightly and not postmerge and not pr" pytest tools` (with `TEST_INCLUDE_FILES`/`TEST_FILTER_PATTERN`
to narrow it, and `TEST_SHARD_INDEX`/`TEST_SHARD_COUNT` to run one CI shard) for a Docker tier
(see `tools/_selection.py`).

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

Fresh ARM/Windows and Isaac Sim wheel installs, minimal workspace installs, and training from an installed wheel are
not validated automatically.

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

## CI images

`build.yaml` builds the test images through `.github/actions/ecr-build-push-pull`: an image whose dependency inputs
are unchanged is reused from ECR under its `deps-<hash>` tag, and a new one is built by BuildKit and pushed straight
to ECR, after its `verify` stage asserts `docker/test/test_image_invariants.py`. Test jobs bind-mount the checkout
over the image's source. See the action's README.

## Conventions

`actionlint` and `zizmor` run in pre-commit and enforce most of these:

- Pin every third-party action to a full commit SHA with its version in a comment.
- Give every workflow a top-level `permissions:` block, `contents: read` unless it needs more; grant writes per job.
- Check out with `persist-credentials: false` unless a later step fetches or pushes with that token.
- Set `timeout-minutes` on every job.
- Pass `${{ }}` values to `run:` scripts through `env:`, never by expanding them in the script.
- Use `uv` (`astral-sh/setup-uv`) for Python, not `actions/setup-python` and pip.
- Set `prune-cache: true` wherever `enable-cache` is on: setup-uv v10 defaults to `false` (v6.8 pruned) and would save the whole
  multi-GB uv cache.
- Suppress a zizmor finding only in `.github/zizmor.yml` or inline, with the reason it is safe.
