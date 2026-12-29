#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Run inside the test image with the checkout mounted at the workspace root.
set -euo pipefail
mkdir -p tests "$XDG_CACHE_HOME" "$HOME/.nv/ComputeCache"
# OVStorage creates its private state directory on first use, which races across workers.
mkdir -p -m 700 "$XDG_DATA_HOME/ovstorage/auth"

if [ -n "${WARP_CACHE_PATH:-}" ]; then
  uv run --no-sync isaaclab -p tools/verify_warp_cache.py
fi
if [ -n "${OVRTX_SHADER_CACHE_SEED:-}" ]; then
  test -n "$(find "$OVRTX_SHADER_CACHE_SEED" -type f -print -quit)"
elif [ -n "${OVRTX_SHADER_CACHE_PATH:-}" ]; then
  probe=$(mktemp "$OVRTX_SHADER_CACHE_PATH/.probe.XXXXXX")
  rm "$probe"
fi
if [ -n "${TEST_WHEELHOUSE_PACKAGES:-}" ]; then
  echo "Installing wheelhouse packages offline: ${TEST_WHEELHOUSE_PACKAGES}"
  uv pip install --python "$VIRTUAL_ENV/bin/python" --no-index --find-links="$TEST_WHEELHOUSE_PATH" --reinstall ${TEST_WHEELHOUSE_PACKAGES}
  if [[ " $TEST_WHEELHOUSE_PACKAGES " == *" ovphysx "* ]]; then
    uv run --no-sync isaaclab -p - <<'PYTHON'
import importlib.metadata
import json
import os
from pathlib import Path

import ovphysx
from packaging.version import Version

expected = Version(json.loads(Path(os.environ["TEST_WHEELHOUSE_MANIFEST"]).read_text())["ovphysx_version"])
installed = Version(importlib.metadata.version("ovphysx"))
runtime = Version(getattr(ovphysx, "__version__", str(installed)))
if installed != expected or runtime != expected:
    raise SystemExit(f"ovphysx wheelhouse version mismatch: installed {installed}, import {runtime}, expected {expected}")
PYTHON
  fi
fi
if [ -n "${TEST_EXTRA_PIP_PACKAGES:-}" ]; then
  echo "Installing extra pip packages: ${TEST_EXTRA_PIP_PACKAGES}"
  bash .github/actions/_lib/with-python-package-retries.sh uv pip install --python "${VIRTUAL_ENV}/bin/python" ${TEST_EXTRA_PIP_PACKAGES}
fi
if [ -n "${TEST_OVERLAY_PACKAGES:-}" ]; then
  overlay="$(mktemp -d)"
  bash .github/actions/_lib/with-python-package-retries.sh uv pip install --python "$VIRTUAL_ENV/bin/python" \
    --target "$overlay" --no-deps ${TEST_OVERLAY_PACKAGES}
  export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
fi
echo CPU_COUNT=$(nproc)
grep MemTotal /proc/meminfo
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -l 5 >/tmp/gpu-samples &
trap 'sed s/^/GPU_SAMPLE,/ /tmp/gpu-samples
if compgen -G "/tmp/visualizer-*" >/dev/null; then
  cat /tmp/visualizer-*
  du -m --max-depth=3 "$HOME/.nv" "$XDG_CACHE_HOME" | sort -nr | head -30 || true
fi' EXIT

# Preserve quoted pytest arguments without evaluating shell expressions.
pytest_args=()
if [ -n "$PYTEST_OPTIONS" ]; then
  python3 -c 'import os, shlex, sys
for arg in shlex.split(os.environ["PYTEST_OPTIONS"]):
    sys.stdout.buffer.write(os.fsencode(arg) + b"\0")' > /tmp/pytest-args
  mapfile -d '' -t pytest_args < /tmp/pytest-args
fi
echo "Starting pytest with path: $TEST_PATH"
uv run --no-sync isaaclab -p -m pytest --ignore=tools/conftest.py "$TEST_PATH" "${pytest_args[@]}" -v --junitxml="tests/$TEST_RESULT_FILE"

if [[ "${TEST_FILTER_PATTERN:-}" == isaaclab_visualizers,* ]]; then
  echo 'Native cache after the regular suite'
  du -m --max-depth=2 "$XDG_CACHE_HOME/ovrtx"
  cat /tmp/visualizer-*
  for mode in warm cold; do
    if [[ $mode == cold ]]; then
      mv "$XDG_CACHE_HOME/ovrtx" /tmp/held-ovrtx
    fi
    first=$(mktemp -d)
    second=$(mktemp -d)
    export CUDA_CACHE_PATH="$(mktemp -d)"
    start=$SECONDS
    uv run --no-sync isaaclab -p -m pytest -q --dist load --maxschedchunk=1 \
      --tx "popen//env:TMPDIR=$first" --tx "popen//env:TMPDIR=$second" \
      source/_isaaclab_testing/test/rendering/test_visualizers_rtx.py
    echo "DERIVED_CACHE $mode took $((SECONDS - start))s"
    cat /tmp/visualizer-*
    du -m --max-depth=2 "$XDG_CACHE_HOME/ovrtx"
  done
fi
