#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
mkdir -p tests "$REPORTS_DIR"

# The headless viewer needs NVIDIA EGL for CUDA buffer sharing. With both Mesa
# and NVIDIA installed, GLVND can enumerate a software device first.
unset DISPLAY WAYLAND_DISPLAY
if [[ -r /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

if [[ -n "$TEST_NODE_IDS_FILE" && -z "$TEST_NODE_IDS_KEY" || -z "$TEST_NODE_IDS_FILE" && -n "$TEST_NODE_IDS_KEY" ]]; then
    echo "::error::Set both test-node-ids-file and test-node-ids-key."
    exit 1
fi
if [[ "$TEST_FILTER_PATTERN" == "not "* ]]; then
    TEST_EXCLUDE_PATTERN="${TEST_EXCLUDE_PATTERN:+$TEST_EXCLUDE_PATTERN,}${TEST_FILTER_PATTERN#not }"
    unset TEST_FILTER_PATTERN
fi
TEST_INCLUDE_FILES=${TEST_INCLUDE_FILES// /}
if [[ -n "$ISAACLAB_STANDALONE_SCRIPT_SCOPE" ]]; then
    export ISAACLAB_RUN_STANDALONE_SCRIPT_TESTS=1
else
    unset ISAACLAB_STANDALONE_SCRIPT_SCOPE ISAACLAB_STANDALONE_VISUALIZER
fi
# Preserve defaults for options whose absence is significant to the test runner.
for key in TEST_SHARD_INDEX TEST_SHARD_COUNT TEST_JOBS CI_MARKER TEST_NODE_IDS_FILE TEST_NODE_IDS_KEY \
    TEST_INCLUDE_FILES TEST_K_EXPR TEST_EXCLUDE_PATTERN TEST_FILTER_PATTERN WARP_CACHE_PATH OVRTX_SHADER_CACHE_PATH; do
    if [[ -z "${!key:-}" ]]; then unset "$key"; fi
done
if [[ "$TEST_CUROBO_ONLY" != true ]]; then unset TEST_CUROBO_ONLY; fi
if [[ "$TEST_QUARANTINED_ONLY" != true ]]; then unset TEST_QUARANTINED_ONLY; fi
if [[ -n "${WARP_CACHE_PATH:-}" ]]; then
    mkdir -p "$WARP_CACHE_PATH"
    uv run --no-sync isaaclab -p tools/verify_warp_cache.py
fi
if [[ -n "${OVRTX_SHADER_CACHE_PATH:-}" ]]; then
    mkdir -p "$OVRTX_SHADER_CACHE_PATH"
    uv run --no-sync isaaclab -p tools/verify_ovrtx_shader_cache.py
fi
if [[ -n "$EXTRA_PIP_PACKAGES" ]]; then
    read -ra packages <<< "$EXTRA_PIP_PACKAGES"
    bash .github/actions/_lib/with-python-package-retries.sh uv pip install --python "$VIRTUAL_ENV/bin/python" "${packages[@]}"
fi
if [[ -n "$EXTRA_UV_PACKAGES" ]]; then
    read -ra packages <<< "$EXTRA_UV_PACKAGES"
    overlay=$(mktemp -d "$RUNNER_TEMP/overlay.XXXXXXXX")
    bash .github/actions/_lib/with-python-package-retries.sh uv pip install --target "$overlay" --no-deps "${packages[@]}"
    export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
fi

pytest_args=()
if [[ -n "$PYTEST_OPTIONS" ]]; then
    python -c 'import shlex, sys; shlex.split(sys.argv[1])' "$PYTEST_OPTIONS"
    mapfile -d '' -t pytest_args < <(
        python -c 'import shlex, sys; [print(s, end="\0") for s in shlex.split(sys.argv[1])]' "$PYTEST_OPTIONS"
    )
fi

status=0
uv run --no-sync isaaclab -p -m pytest --ignore=tools/conftest.py "$TEST_PATH" "${pytest_args[@]}" \
    -v --junitxml="tests/$TEST_RESULT_FILE" || status=$?
for item in "$TEST_RESULT_FILE" comparison-images ovrtx-logs hang-dumps; do
    if [[ -e "tests/$item" ]]; then cp -r "tests/$item" "$REPORTS_DIR/"; fi
done
exit "$status"
