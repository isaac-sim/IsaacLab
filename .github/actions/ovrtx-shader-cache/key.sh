#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Computes the collection prefix, per-run write key and host directory for the
# standalone OVRTX shader cache, and appends them to $GITHUB_OUTPUT.
#
# Every mode of the action runs this, so the collection a job restores from and
# the one it saves to cannot drift. Only values that stay constant for the
# lifetime of a job may be keyed on.
#
# Reads: GITHUB_WORKSPACE (for pyproject.toml), RUNNER_OS, RUNNER_ARCH,
# RUNNER_TEMP, GITHUB_SHA, GITHUB_RUN_ID, GITHUB_RUN_ATTEMPT.

set -euo pipefail

# nv_shadercache holds NVIDIA Vulkan driver PSO blobs, which are only valid for
# the GPU architecture and driver version that compiled them, so both gate every
# entry. Missing values fail rather than default: head and tr succeed on empty
# input, so the captured values have to be tested directly.
driver_ver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
gpu_arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.' || true)"
if [ -z "${driver_ver}" ] || [ -z "${gpu_arch}" ]; then
  echo "::error::nvidia-smi reported no driver version or compute capability; cannot key the OVRTX shader cache"
  exit 1
fi

# [tool.isaaclab.versions].ovrtx in pyproject.toml, the single source of truth
# resolve-ov-pins reads to build the pip specifier CI actually installs from
# (a special internal release, not the public wheel uv.lock would resolve), so
# the key stays a function of the commit and an upstream release cannot re-key
# every open PR onto a cold collection.
ovrtx_ver="$(awk -F'"' '
  /^\[tool\.isaaclab\.versions\]/ { in_section = 1; next }
  /^\[/ { in_section = 0 }
  in_section && /^ovrtx[[:space:]]*=/ { print $2; exit }
' "${GITHUB_WORKSPACE}/pyproject.toml" || true)"
if [ -z "${ovrtx_ver}" ]; then
  echo "::error::pyproject.toml [tool.isaaclab.versions] has no entry for ovrtx"
  exit 1
fi

# Cache keys may not contain commas.
sanitize() { printf '%s' "$1" | tr -c 'A-Za-z0-9._-' '_'; }

base="v1-${RUNNER_OS}-${RUNNER_ARCH}-sm${gpu_arch}-drv$(sanitize "$driver_ver")"
# Keep the ovrtx-kitless- prefix and kitless/ leaf path so existing cache entries hit.
collection="ovrtx-kitless-${base}-ovrtx$(sanitize "$ovrtx_ver")"
host_dir="${RUNNER_TEMP}/isaaclab-ovrtx-shader-cache/kitless"

# Write key is unique per run so each cumulative snapshot is its own immutable
# entry; restore matches the collection prefix, newest first.
echo "collection=${collection}" >> "$GITHUB_OUTPUT"
echo "key=${collection}-${GITHUB_SHA}-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}" >> "$GITHUB_OUTPUT"
echo "restore-keys=${collection}-" >> "$GITHUB_OUTPUT"
echo "host-dir=${host_dir}" >> "$GITHUB_OUTPUT"

echo "OVRTX shader cache collection (driver ${driver_ver}, sm${gpu_arch}): ${collection}"
