#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

set -uo pipefail

: "${CHECKOUT_ROOT:?}" "${BENCHMARK_OUTPUT:?}" "${SOURCE_REVISION_LAUNCHER:?}"
: "${SOURCE_MANIFEST:?}" "${BENCHMARK_LEGS:?}" "${JIT_CACHE_ROOT:?}"
: "${GITHUB_RUN_ID:?}" "${GITHUB_RUN_ATTEMPT:?}"
BENCHMARK_ROLE="${BENCHMARK_ROLE:-}"

mkdir -p "${JIT_CACHE_ROOT}/warp" "${JIT_CACHE_ROOT}/nv" || exit 1
export WARP_CACHE_PATH="$JIT_CACHE_ROOT/warp" CUDA_CACHE_PATH="$JIT_CACHE_ROOT/nv"
cd "$CHECKOUT_ROOT" || exit 1

benchmark_pid=""
cleanup_benchmark() {
  if [ -n "$benchmark_pid" ]; then
    kill "$benchmark_pid" 2>/dev/null || true
    wait "$benchmark_pid" 2>/dev/null || true
    benchmark_pid=""
  fi
}
trap cleanup_benchmark EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

run_attempt() {
  local output="${BENCHMARK_OUTPUT}/${leg}/sample-${sample}"
  local -a options=()
  read -ra options <<< "$args"
  python3 "$SOURCE_REVISION_LAUNCHER" check --checkout-root "$CHECKOUT_ROOT" \
    --manifest "$SOURCE_MANIFEST" --output-dir "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}" || return 1
  timeout "${bench_timeout_s}" uv run --no-sync python "$SOURCE_REVISION_LAUNCHER" run \
    --manifest "$SOURCE_MANIFEST" --checkout-root "$CHECKOUT_ROOT" --output-dir "$output" \
    benchmark runtime --task "$task" --num_envs "$num_envs" --num_steps 200 --warmup_steps 100 \
    --seed 42 --benchmark_formatter schema --output_path "$output" "${options[@]}" &
  benchmark_pid=$!
  # Bash can run cancellation traps while waiting with its builtin wait.
  wait "$benchmark_pid"
  local status=$?
  benchmark_pid=""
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
  mkdir -p "${BENCHMARK_OUTPUT}/${leg}"
  leg_ok=true
  # Use separate runs for ASV because frames from one simulation are not independent samples.
  for sample in 1 2 3; do
    mkdir -p "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}"
    if ! run_attempt; then
      echo "::warning::${leg} sample ${sample} failed; retrying once"
      rm -f "${BENCHMARK_OUTPUT}/${leg}/sample-${sample}/"benchmark_runtime_*.json
      if ! run_attempt; then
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
