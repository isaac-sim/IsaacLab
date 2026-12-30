#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

set -uo pipefail

: "${CHECKOUT_ROOT:?}" "${BENCHMARK_OUTPUT:?}" "${SOURCE_REVISION_LAUNCHER:?}"
: "${SOURCE_MANIFEST:?}" "${BENCHMARK_LEGS:?}" "${CI_IMAGE_TAG:?}" "${JIT_CACHE_ROOT:?}"
: "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"
BENCHMARK_ROLE="${BENCHMARK_ROLE:-}"

install -d -m 0777 "${JIT_CACHE_ROOT}/warp" "${JIT_CACHE_ROOT}/nv"
# Make restored cache files and folders writable inside Docker.
chmod -R a+rwX "${JIT_CACHE_ROOT}" || exit 1

container=""
benchmark_pid=""
cleanup_container() {
  if [ -n "$container" ]; then
    docker rm -f "$container" >/dev/null 2>&1 || true
  fi
  if [ -n "$benchmark_pid" ]; then
    kill "$benchmark_pid" 2>/dev/null || true
    wait "$benchmark_pid" 2>/dev/null || true
    benchmark_pid=""
  fi
}
# The base and PR each get an empty dependency cache, discarded after their samples.
dependency_cache="$(mktemp -d)" || exit 1
trap 'cleanup_container; rm -rf -- "$dependency_cache"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_attempt() {
  local attempt="$1"
  local -a measurement_mounts=()
  if [ -n "${PERF_MEASUREMENT_ROOT:-}" ]; then
    measurement_mounts=(
      -v "$PERF_MEASUREMENT_ROOT/source/isaaclab/isaaclab/benchmark:/workspace/isaaclab/source/isaaclab/isaaclab/benchmark:ro"
      -v "$PERF_MEASUREMENT_ROOT/source/isaaclab/isaaclab/utils/timer.py:/workspace/isaaclab/source/isaaclab/isaaclab/utils/timer.py:ro"
    )
  fi
  container="performance-regression-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}-${BENCHMARK_ROLE:+${BENCHMARK_ROLE}-}${leg}-${sample}-${attempt}"
  cleanup_container
  python3 "$SOURCE_REVISION_LAUNCHER" check --checkout-root "$CHECKOUT_ROOT" \
    --manifest "$SOURCE_MANIFEST" --output-dir "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}" || return 1
  # Mount the selected checkout over the image's cached code.
  timeout "${bench_timeout_s}" docker run --name "$container" --gpus all --network=host \
    --ipc=private --shm-size "$(df -B1 /dev/shm | awk 'NR==2 {print $2}')" \
    --user "$(id -u):$(id -g)" \
    -e PERF_DEPENDENCY_CACHE=/tmp/dependency-cache \
    -v "$dependency_cache:/tmp/dependency-cache" \
    -e HOME=/tmp/isaaclab-ci-home \
    -e XDG_CACHE_HOME=/tmp/isaaclab-ci-home/.cache \
    -e XDG_DATA_HOME=/tmp/isaaclab-ci-home/.local/share \
    -e UV_CACHE_DIR=/tmp/isaaclab-ci-home/.cache/uv \
    -e "USER=$(id -un)" -e "LOGNAME=$(id -un)" \
    -e WARP_CACHE_PATH=/tmp/jit-cache/warp \
    -e CUDA_CACHE_PATH=/tmp/jit-cache/nv \
    -v "${JIT_CACHE_ROOT}:/tmp/jit-cache" \
    -v "${CHECKOUT_ROOT}/source:/workspace/isaaclab/source:rw" \
    -v "${CHECKOUT_ROOT}/scripts:/workspace/isaaclab/scripts:ro" \
    "${measurement_mounts[@]}" \
    -v "${SOURCE_REVISION_LAUNCHER}:/tmp/source_revision.py:ro" \
    -v "${SOURCE_MANIFEST}:/tmp/source-manifest.json:ro" \
    --entrypoint bash "$CI_IMAGE_TAG" -c \
    "set -euo pipefail
    mkdir -p /tmp/benchmark-output /tmp/isaaclab-ci-home/.cache /tmp/isaaclab-ci-home/.local/share
    # Use the CLI launcher to keep verification in the benchmark's Python process.
    uv run --no-sync isaaclab -p /tmp/source_revision.py run \
      --manifest /tmp/source-manifest.json \
      --checkout-root /workspace/isaaclab \
      --output-dir /tmp/benchmark-output \
      benchmark runtime \
      --task '$task' \
      --num_envs '$num_envs' \
      --num_steps 200 \
      --warmup_steps 100 \
      --seed 42 \
      --benchmark_formatter schema \
      --output_path /tmp/benchmark-output \
      $args" &
  benchmark_pid=$!
  # Bash can run cancellation traps while waiting with its builtin wait.
  wait "$benchmark_pid"
  local status=$?
  benchmark_pid=""
  docker cp "$container:/tmp/benchmark-output/." "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}/" 2>/dev/null || true
  cleanup_container
  container=""
  python3 "$SOURCE_REVISION_LAUNCHER" check --checkout-root "$CHECKOUT_ROOT" \
    --manifest "$SOURCE_MANIFEST" --output-dir "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}" || status=1
  local -a bundles
  mapfile -t bundles < <(find "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}" -maxdepth 1 -type f -name 'benchmark_runtime_*.json')
  if [ "$status" -eq 0 ] && [ "${#bundles[@]}" -ne 1 ]; then
    echo "::error::${leg} exited 0 but did not produce exactly one benchmark JSON"
    return 1
  fi
  return "$status"
}

failed_legs=()
while IFS='|' read -r leg task num_envs bench_timeout_s args; do
  if [ -n "${PERF_MEASUREMENT_ROOT:-}" ]; then
    bench_timeout_s=$((bench_timeout_s / 2))
  fi
  echo "::group::performance-regression: ${BENCHMARK_ROLE:+${BENCHMARK_ROLE}: }${leg}"
  install -d -m 0777 "${BENCHMARK_OUTPUT}/${leg}"
  leg_ok=true
  # Use separate runs for ASV because frames from one simulation are not independent samples.
  for sample in 1 2 3; do
    mkdir -p "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}"
    if ! run_attempt 1; then
      echo "::warning::${leg} sample ${sample} failed; retrying once"
      rm -f "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}/"benchmark_runtime_*.json
      if ! run_attempt 2; then
        echo "::error::${leg} sample ${sample} failed on both attempts"
        leg_ok=false
        break
      fi
    fi
  done
  if [ "$leg_ok" = true ]; then
    echo ok > "${BENCHMARK_OUTPUT}/${leg}/status"
  else
    echo failed > "${BENCHMARK_OUTPUT}/${leg}/status"
    failed_legs+=("$leg")
  fi
  echo "::endgroup::"
done < "$BENCHMARK_LEGS"

if [ "${#failed_legs[@]}" -gt 0 ]; then
  echo "::error::performance-regression: failed combination(s): ${failed_legs[*]}"
  exit 1
fi
