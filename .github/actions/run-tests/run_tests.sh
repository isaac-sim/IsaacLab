#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Body of the 'Run Tests in Docker Container' step, kept in a file because a composite action's run: block is
# capped at 21000 characters. Every input arrives as an environment variable set by action.yml.

# Function to run tests in Docker container
run_tests() {
  local test_path="$TEST_PATH"
  local result_file="$RESULT_FILE"
  local container_name="$CONTAINER_NAME"
  local image_tag="$IMAGE_TAG"
  local reports_dir="$REPORTS_DIR"
  local pytest_options="${PYTEST_OPTIONS:-}"
  local filter_pattern="${FILTER_PATTERN:-}"
  local exclude_pattern="${EXCLUDE_PATTERN:-}"
  local include_files="${INCLUDE_FILES:-}"
  local shard_index="${SHARD_INDEX:-}"
  local shard_count="${SHARD_COUNT:-}"
  local volume_mount_source="$VOLUME_MOUNT_SOURCE"
  local extra_pip_packages="${EXTRA_PIP_PACKAGES:-}"
  local test_node_ids_file="${TEST_NODE_IDS_FILE:-}"
  local test_node_ids_key="${TEST_NODE_IDS_KEY:-}"
  local wheelhouse_host_dir="${WHEELHOUSE_HOST_DIR:-}"
  local wheelhouse_packages="${WHEELHOUSE_PACKAGES:-}"
  local test_k_expr="${TEST_K_EXPR_INPUT:-}"
  local ci_marker="${CI_MARKER_INPUT:-}"
  local standalone_script_scope="${STANDALONE_SCRIPT_SCOPE:-}"
  local standalone_script_visualizer="${STANDALONE_SCRIPT_VISUALIZER:-}"
  local standalone_script_runtime_group="${STANDALONE_SCRIPT_RUNTIME_GROUP:-}"
  local warp_cache_host_dir="${WARP_CACHE_HOST_DIR:-}"
  local extra_uv_packages="${EXTRA_UV_PACKAGES:-}"
  local ovrtx_shader_cache_host_dir="${OVRTX_SHADER_CACHE_HOST_DIR:-}"
  local test_jobs="${TEST_JOBS_INPUT:-}"
  local logs_pid=""
  local wait_pid=""
  local docker_wait_file="/tmp/.docker_exit_${container_name}"
  local docker_runtime_dir=""

  # Kill the container immediately if the runner is cancelled.
  # The GitHub Actions runner can deliver HUP, INT, or TERM on cancellation
  # (see actions/runner#1309). Trap all three so the cleanup always fires.
  # shellcheck disable=SC2064
  trap "echo '::warning::Cancellation signal - killing container ${container_name}'; \
        docker kill '${container_name}' 2>/dev/null || true; \
        docker rm -fv '${container_name}' 2>/dev/null || true; \
        rm -f '${docker_wait_file}'; \
        if [ -n \"\$docker_runtime_dir\" ]; then rm -rf \"\$docker_runtime_dir\" 2>/dev/null || true; fi; \
        if [ -n \"\$logs_pid\" ]; then kill \"\$logs_pid\" 2>/dev/null || true; fi; \
        if [ -n \"\$wait_pid\" ]; then kill \"\$wait_pid\" 2>/dev/null || true; fi; \
        exit 130" HUP INT TERM

  echo "::group::Configuration / Setup"
  echo "Running tests in: $test_path"
  if [ -n "$pytest_options" ]; then
    echo "With pytest options: $pytest_options"
  fi
  if [ -n "$extra_pip_packages" ]; then
    echo "With extra pip packages: $extra_pip_packages"
  fi
  if [ -n "$extra_uv_packages" ]; then
    echo "With extra uv packages: $extra_uv_packages"
  fi
  if [ -n "$wheelhouse_host_dir" ]; then
    echo "With wheelhouse host directory: $wheelhouse_host_dir"
  fi
  if [ -n "$wheelhouse_packages" ]; then
    echo "With wheelhouse packages: $wheelhouse_packages"
  fi
  if [ -n "$filter_pattern" ]; then
    echo "With filter pattern: $filter_pattern"
  fi
  if [ -n "$exclude_pattern" ]; then
    echo "With exclude pattern: $exclude_pattern"
  fi
  if [ -n "$include_files" ]; then
    echo "Include files: $include_files"
  fi
  if [ -n "$test_node_ids_file" ]; then
    echo "Test node IDs file: $test_node_ids_file"
  fi
  if [ -n "$test_node_ids_key" ]; then
    echo "Test node IDs key: $test_node_ids_key"
  fi
  if [ -n "$shard_index" ] && [ -n "$shard_count" ]; then
    echo "Shard: $shard_index of $shard_count"
  fi

  if [ -n "$test_node_ids_file" ] || [ -n "$test_node_ids_key" ]; then
    if [ -z "$test_node_ids_file" ] || [ -z "$test_node_ids_key" ]; then
      echo "Both test-node-ids-file and test-node-ids-key must be set together"
      return 1
    fi
    export TEST_NODE_IDS_FILE="$test_node_ids_file"
    export TEST_NODE_IDS_KEY="$test_node_ids_key"
  fi

  if [ -z "$volume_mount_source" ]; then
    echo "::error::volume-mount-source is required: tests run against the bind-mounted checkout"
    return 1
  fi

  # Create reports directory
  mkdir -p "$reports_dir"

  # Clean up any existing container
  docker rm -fv "$container_name" 2>/dev/null || true

  # Build Docker environment variables
  local -a docker_env_args=(
    -e "OMNI_KIT_ACCEPT_EULA=yes"
    -e "ACCEPT_EULA=Y"
    -e "OMNI_KIT_DISABLE_CUP=1"
    -e "ISAAC_SIM_HEADLESS=1"
    -e "ISAAC_SIM_LOW_MEMORY=1"
    -e "PYTHONUNBUFFERED=1"
    -e "PYTHONIOENCODING=utf-8"
    -e "GITHUB_ACTIONS=${GITHUB_ACTIONS:-}"
    -e "TEST_RESULT_FILE=$result_file"
  )

  if [ -n "$include_files" ]; then
    # conftest.py splits on commas and strips whitespace, so compact form works fine.
    include_files_compact="${include_files// /}"
    docker_env_args+=(-e "TEST_INCLUDE_FILES=$include_files_compact")
    echo "Setting TEST_INCLUDE_FILES=$include_files_compact"
  fi

  if [ -n "${TEST_NODE_IDS:-}" ]; then
    docker_env_args+=(-e TEST_NODE_IDS)
    echo "Setting TEST_NODE_IDS"
  fi

  if [ -n "${TEST_NODE_IDS_FILE:-}" ]; then
    docker_env_args+=(-e TEST_NODE_IDS_FILE -e TEST_NODE_IDS_KEY)
    echo "Setting TEST_NODE_IDS_FILE=$TEST_NODE_IDS_FILE TEST_NODE_IDS_KEY=$TEST_NODE_IDS_KEY"
  fi

  if [ -n "$shard_index" ] && [ -n "$shard_count" ]; then
    docker_env_args+=(-e "TEST_SHARD_INDEX=$shard_index" -e "TEST_SHARD_COUNT=$shard_count")
    echo "Setting TEST_SHARD_INDEX=$shard_index TEST_SHARD_COUNT=$shard_count"
  fi

  if [ -n "$filter_pattern" ]; then
    if [[ "$filter_pattern" == "not "* ]]; then
      # Handle "not <pattern>" case - note the trailing space to avoid
      # matching words that happen to start with "not".
      filter_exclude_pattern="${filter_pattern#not }"
      if [ -n "$exclude_pattern" ]; then
        exclude_pattern="${exclude_pattern},${filter_exclude_pattern}"
      else
        exclude_pattern="$filter_exclude_pattern"
      fi
    else
      # Handle positive pattern case
      docker_env_args+=(-e "TEST_FILTER_PATTERN=$filter_pattern")
      echo "Setting include pattern: $filter_pattern"
    fi
  else
    echo "No filter pattern provided"
  fi

  if [ -n "$exclude_pattern" ]; then
    docker_env_args+=(-e "TEST_EXCLUDE_PATTERN=$exclude_pattern")
    echo "Setting exclude pattern: $exclude_pattern"
  fi

  if [ -n "$extra_pip_packages" ]; then
    export TEST_EXTRA_PIP_PACKAGES="$extra_pip_packages"
    docker_env_args+=(-e TEST_EXTRA_PIP_PACKAGES)
  fi
  if [ -n "$extra_uv_packages" ]; then
    export TEST_EXTRA_UV_PACKAGES="$extra_uv_packages"
    docker_env_args+=(-e TEST_EXTRA_UV_PACKAGES)
  fi

  if [ -n "$test_k_expr" ]; then
    export TEST_K_EXPR="$test_k_expr"
    docker_env_args+=(-e TEST_K_EXPR)
    echo "Setting per-file pytest -k expression: $test_k_expr"
  fi

  if [ -n "$test_jobs" ]; then
    docker_env_args+=(-e "TEST_JOBS=$test_jobs")
    echo "Setting TEST_JOBS=$test_jobs"
  fi

  if [ -n "$ci_marker" ]; then
    docker_env_args+=(-e "CI_MARKER=$ci_marker")
    echo "Setting CI_MARKER=$ci_marker"
  fi

  if [ "${ALLOW_EMPTY_SELECTION:-false}" = "true" ]; then
    docker_env_args+=(-e "TEST_ALLOW_EMPTY_SELECTION=1")
    echo "Allowing this run to select zero tests"
  fi

  # Set by the multi-GPU smoke steps: fail rather than skip on a runner with too few GPUs.
  [ -z "${ISAACLAB_TEST_REQUIRE_MULTI_GPU:-}" ] || docker_env_args+=(-e ISAACLAB_TEST_REQUIRE_MULTI_GPU)
  # Set by the kitless legacy rendering job: fail rather than skip when OptiX is not importable.
  [ -z "${ISAACLAB_TEST_REQUIRE_OPTIX:-}" ] || docker_env_args+=(-e ISAACLAB_TEST_REQUIRE_OPTIX)
  # Set by the split-GPU rendering step to select GPUs explicitly; see isaaclab.test.utils.devices.
  [ -z "${ISAACLAB_TEST_DEVICES:-}" ] || docker_env_args+=(-e ISAACLAB_TEST_DEVICES)

  if [ -n "$standalone_script_scope" ]; then
    docker_env_args+=(
      -e "ISAACLAB_RUN_STANDALONE_SCRIPT_TESTS=1"
      -e "ISAACLAB_STANDALONE_SCRIPT_SCOPE=$standalone_script_scope"
      -e "ISAACLAB_STANDALONE_VISUALIZER=$standalone_script_visualizer"
    )
    echo "Running standalone scripts in scope '$standalone_script_scope' with visualizer '$standalone_script_visualizer'"
    if [ -n "$standalone_script_runtime_group" ]; then
      docker_env_args+=(-e "ISAACLAB_STANDALONE_SCRIPT_RUNTIME_GROUP=$standalone_script_runtime_group")
      echo "Standalone backend-runtime group: $standalone_script_runtime_group"
    fi
  fi

  # Volume mount for deps-cache-hit mode: bind-mount the checked-out
  # source code over /workspace/isaaclab instead of baking it into the image.
  local -a docker_volume_args=()
  local -a docker_user_args=()
  if [ -n "$volume_mount_source" ]; then
    host_uid="$(id -u)"
    host_gid="$(id -g)"
    host_user="$(id -un)"
    # Kit writes generated cache, config, data, and log files outside
    # the Isaac Lab source tree. Provide writable runtime storage for
    # host-uid test runs, mirroring the compose/singularity mounts.
    docker_runtime_dir="$(mktemp -d "${RUNNER_TEMP:-/tmp}/isaaclab-docker-runtime.XXXXXX")"
    mkdir -p \
      "${docker_runtime_dir}/home/.cache" \
      "${docker_runtime_dir}/home/.local/share/ov/data" \
      "${docker_runtime_dir}/home/.local/share/ov/pkg" \
      "${docker_runtime_dir}/home/.nv/ComputeCache" \
      "${docker_runtime_dir}/home/.nvidia-omniverse/config" \
      "${docker_runtime_dir}/home/.nvidia-omniverse/logs" \
      "${docker_runtime_dir}/home/Documents/Kit/shared" \
      "${docker_runtime_dir}/isaac-sim/kit/cache" \
      "${docker_runtime_dir}/isaac-sim/kit/data" \
      "${docker_runtime_dir}/isaac-sim/kit/logs" \
      "${docker_runtime_dir}/isaac-sim/cache" \
      "${docker_runtime_dir}/isaac-sim/computecache" \
      "${docker_runtime_dir}/isaac-sim/config" \
      "${docker_runtime_dir}/isaac-sim/data" \
      "${docker_runtime_dir}/isaac-sim/logs" \
      "${docker_runtime_dir}/isaac-sim/pkg"
    docker_volume_args=(
      -v "${volume_mount_source}:/workspace/isaaclab:rw"
      # Hide .git as the images do: the checkout's config requires Git LFS, which they do not ship.
      --tmpfs /workspace/isaaclab/.git
      -v "${docker_runtime_dir}/home:/tmp/isaaclab-ci-home:rw"
      -v "${docker_runtime_dir}/isaac-sim/kit/cache:/isaac-sim/kit/cache:rw"
      -v "${docker_runtime_dir}/isaac-sim/kit/data:/isaac-sim/kit/data:rw"
      -v "${docker_runtime_dir}/isaac-sim/kit/logs:/isaac-sim/kit/logs:rw"
      -v "${docker_runtime_dir}/isaac-sim/cache:/isaac-sim/.cache:rw"
      -v "${docker_runtime_dir}/isaac-sim/computecache:/isaac-sim/.nv/ComputeCache:rw"
      -v "${docker_runtime_dir}/isaac-sim/config:/isaac-sim/.nvidia-omniverse/config:rw"
      -v "${docker_runtime_dir}/isaac-sim/data:/isaac-sim/.local/share/ov/data:rw"
      -v "${docker_runtime_dir}/isaac-sim/logs:/isaac-sim/.nvidia-omniverse/logs:rw"
      -v "${docker_runtime_dir}/isaac-sim/pkg:/isaac-sim/.local/share/ov/pkg:rw"
    )
    docker_user_args=(--user "${host_uid}:${host_gid}")
    docker_env_args+=(
      -e "HOME=/tmp/isaaclab-ci-home"
      -e "XDG_CACHE_HOME=/tmp/isaaclab-ci-home/.cache"
      -e "XDG_DATA_HOME=/tmp/isaaclab-ci-home/.local/share"
      # The image's /var/cache/hub belongs to uid 1000, not necessarily the host uid.
      -e "HUB__CACHE__PATH=/tmp/isaaclab-ci-home/.cache/hub"
      -e "USER=${host_user}"
      -e "LOGNAME=${host_user}"
    )
    echo "🔵 Volume-mounting ${volume_mount_source} >> /workspace/isaaclab"
    echo "🔵 Mounting writable Docker runtime storage from ${docker_runtime_dir}"
    echo "🔵 Running volume-mounted container as host uid:gid ${host_uid}:${host_gid} (${host_user})"
  fi

  # Must follow the volume_mount_source block, which assigns rather than
  # appends to docker_volume_args. The caller creates the directory.
  if [ -n "$warp_cache_host_dir" ]; then
    docker_volume_args+=(-v "${warp_cache_host_dir}:/tmp/isaaclab-warp-cache:rw")
    docker_env_args+=(-e "WARP_CACHE_PATH=/tmp/isaaclab-warp-cache")
  fi

  if [ -n "$ovrtx_shader_cache_host_dir" ]; then
    # Canonical OVRTX shader cache mount layout; other boundaries refer here.
    #   host kit/     -> /isaac-sim/kit/cache/nv_shadercache  (Kit rendering)
    #   host kitless/ -> OVRTX_SHADER_CACHE_PATH              (standalone OVRTXRenderer)
    #
    # kit/ is a nested bind mount overlaying the nv_shadercache directory that the
    # enclosing kit/cache tmpdir mount would otherwise present as empty; Docker
    # sorts mounts by destination depth, so the deeper path wins regardless of
    # declaration order. kitless/ goes through an env var instead because
    # OVRTXRenderer applies it as a carb setting. Both paths are exported so
    # verify_ovrtx_shader_cache.py can confirm each mount landed.
    kit_cache_dir="${ovrtx_shader_cache_host_dir}/kit"
    kitless_cache_dir="${ovrtx_shader_cache_host_dir}/kitless"
    mkdir -p "$kit_cache_dir" "$kitless_cache_dir"
    docker_volume_args+=(
      -v "${kit_cache_dir}:/isaac-sim/kit/cache/nv_shadercache:rw"
      -v "${kitless_cache_dir}:/tmp/isaaclab-ovrtx-kitless-cache:rw"
    )
    docker_env_args+=(
      -e "OVRTX_SHADER_CACHE_PATH=/tmp/isaaclab-ovrtx-kitless-cache"
      -e "OVRTX_KIT_SHADER_CACHE_PATH=/isaac-sim/kit/cache/nv_shadercache"
    )
  fi

  if [ -n "$wheelhouse_host_dir" ]; then
    if [ -z "$wheelhouse_packages" ]; then
      echo "::error::wheelhouse-host-dir was provided but wheelhouse-packages is empty"
      return 1
    fi
    if [ ! -d "${wheelhouse_host_dir}/wheelhouse" ]; then
      echo "::error::wheelhouse directory not found: ${wheelhouse_host_dir}/wheelhouse"
      return 1
    fi
    if [ ! -f "${wheelhouse_host_dir}/manifest.json" ]; then
      echo "::error::wheelhouse manifest not found: ${wheelhouse_host_dir}/manifest.json"
      return 1
    fi

    export TEST_WHEELHOUSE_PACKAGES="$wheelhouse_packages"
    docker_volume_args+=(
      -v "${wheelhouse_host_dir}/wheelhouse:/tmp/ovphysx-wheelhouse:ro"
      -v "${wheelhouse_host_dir}/manifest.json:/tmp/ovphysx-wheelhouse-manifest.json:ro"
    )
    docker_env_args+=(
      -e "TEST_WHEELHOUSE_PATH=/tmp/ovphysx-wheelhouse"
      -e "TEST_WHEELHOUSE_MANIFEST=/tmp/ovphysx-wheelhouse-manifest.json"
      -e TEST_WHEELHOUSE_PACKAGES
    )
    echo "Mounting wheelhouse at /tmp/ovphysx-wheelhouse"
  fi

  printf "Docker environment arguments:"
  printf " %q" "${docker_env_args[@]}"
  printf "\n"
  echo "::endgroup::"

  local -a pytest_args=()
  if [ -n "$pytest_options" ]; then
    if ! python3 -c "import shlex, sys; shlex.split(sys.argv[1])" "$pytest_options"; then
      echo "::error::pytest-options contains invalid shell-style quoting"
      return 1
    fi
    mapfile -d '' -t pytest_args < <(
      python3 -c \
        "import shlex, sys; [sys.stdout.buffer.write(arg.encode() + b'\\0') for arg in shlex.split(sys.argv[1])]" \
        "$pytest_options"
    )
  fi

  # Run tests in a detached container and follow logs.  Running detached
  # means the container lifecycle is independent of the shell - if the
  # runner kills this step on cancellation, the `if: always()` cleanup
  # step can still `docker kill` the container reliably.
  # `docker logs -f` is the foreground process and is trivially killable.
  echo "🔵 Starting Docker container for tests..."
  docker run -d --name "$container_name" \
    --init --stop-timeout 5 \
    --entrypoint bash --gpus all --network=host \
    -v "$PWD/.github/actions/_lib/with-python-package-retries.sh:/with-python-package-retries.sh:ro" \
    --security-opt=no-new-privileges:true \
    --memory="$(echo "$(free -m | awk '/^Mem:/{print $2}') * 0.9 / 1" | bc)m" \
    --cpus="$(echo "$(nproc) * 0.9" | bc)" \
    --oom-kill-disable=false \
    --ulimit nofile=65536:65536 \
    --ulimit nproc=4096:4096 \
    "${docker_volume_args[@]}" \
    "${docker_user_args[@]}" \
    "${docker_env_args[@]}" \
    "$image_tag" \
    -c "
      set -e
      test_path=\"\$1\"
      result_file=\"\$2\"
      shift 2
      cd /workspace/isaaclab
      mkdir -p tests
      # The runtime mounts above create /isaac-sim in every image. Link it only where Kit
      # lives there: in the kit-less image the link would read as a downloaded Isaac Sim,
      # which uv run isaaclab refuses to combine with the image's VIRTUAL_ENV.
      rm -f _isaac_sim
      if [ -x /isaac-sim/python.sh ]; then ln -s /isaac-sim _isaac_sim; fi
      if [ -n \"\${WARP_CACHE_PATH:-}\" ]; then
        uv run --no-sync isaaclab -p tools/verify_warp_cache.py
      fi
      if [ -n \"\${OVRTX_SHADER_CACHE_PATH:-}\" ] || [ -n \"\${OVRTX_KIT_SHADER_CACHE_PATH:-}\" ]; then
        uv run --no-sync isaaclab -p tools/verify_ovrtx_shader_cache.py
      fi
      if [ -n \"\${TEST_WHEELHOUSE_PACKAGES:-}\" ]; then
        if [ ! -d \"\${TEST_WHEELHOUSE_PATH:-}\" ]; then
          echo \"Wheelhouse path is missing: \${TEST_WHEELHOUSE_PATH:-}\"
          exit 1
        fi
        if [ ! -f \"\${TEST_WHEELHOUSE_MANIFEST:-}\" ]; then
          echo \"Wheelhouse manifest is missing: \${TEST_WHEELHOUSE_MANIFEST:-}\"
          exit 1
        fi

        echo \"Installing wheelhouse packages offline: \${TEST_WHEELHOUSE_PACKAGES}\"
        uv pip uninstall --python \"\${VIRTUAL_ENV}/bin/python\" \${TEST_WHEELHOUSE_PACKAGES} || true
        uv pip install --python \"\${VIRTUAL_ENV}/bin/python\" --no-index --find-links=\"\${TEST_WHEELHOUSE_PATH}\" --upgrade --reinstall \${TEST_WHEELHOUSE_PACKAGES}

        case \" \${TEST_WHEELHOUSE_PACKAGES} \" in
          *\" ovphysx \"*)
            uv run --no-sync isaaclab -p -c \"import importlib.metadata,json,os,pathlib; from packaging.version import Version; manifest=json.loads(pathlib.Path(os.environ['TEST_WHEELHOUSE_MANIFEST']).read_text(encoding='utf-8')); expected=manifest.get('ovphysx_version'); actual=importlib.metadata.version('ovphysx'); print(f'Resolved ovphysx package version: {actual}'); print(f'Wheelhouse manifest ovphysx version: {expected}'); import ovphysx; runtime=getattr(ovphysx, '__version__', actual); print(f'Imported ovphysx runtime version: {runtime}'); raise SystemExit(0 if Version(actual) == Version(expected) and Version(runtime) == Version(expected) else f'ovphysx version mismatch: installed {actual}, import {runtime}, manifest {expected}')\"
            ;;
        esac
      fi
      if [ -n \"\${TEST_EXTRA_PIP_PACKAGES:-}\" ]; then
        echo \"Installing extra pip packages: \${TEST_EXTRA_PIP_PACKAGES}\"
        bash /with-python-package-retries.sh uv pip install --python \"\${VIRTUAL_ENV}/bin/python\" \${TEST_EXTRA_PIP_PACKAGES}
        case \" \${TEST_EXTRA_PIP_PACKAGES} \" in
          *\" leapp\"*)
            echo \"Resolved LEAPP package:\"
            uv pip show --python \"\${VIRTUAL_ENV}/bin/python\" leapp || true
            ;;
        esac
      fi
      if [ -n \"\${TEST_EXTRA_UV_PACKAGES:-}\" ]; then
        echo \"Installing extra packages with uv: \${TEST_EXTRA_UV_PACKAGES}\"
        isaac_python=\"\${VIRTUAL_ENV}/bin/python\"
        isaac_user_site=\"\$(uv run --no-sync python -c 'import site; print(site.getusersitepackages())')\"
        uv_executable=\"\$(command -v uv)\"
        bash /with-python-package-retries.sh \"\${uv_executable}\" pip install --python \"\${isaac_python}\" --target \"\${isaac_user_site}\" \${TEST_EXTRA_UV_PACKAGES}
        # Isaac Sim puts bundled packages ahead of the user site. Overlay only
        # the explicitly requested packages so compatible direct pins win
        # without shadowing bundled transitive dependencies such as NumPy.
        isaac_uv_overlay=\"\$(mktemp -d)\"
        bash /with-python-package-retries.sh \"\${uv_executable}\" pip install --python \"\${isaac_python}\" --target \"\${isaac_uv_overlay}\" --no-deps \${TEST_EXTRA_UV_PACKAGES}
        export PYTHONPATH=\"\${isaac_uv_overlay}\${PYTHONPATH:+:\${PYTHONPATH}}\"
      fi
      echo \"Starting pytest with path: \${test_path}\"
      uv run --no-sync isaaclab -p -m pytest --ignore=tools/conftest.py \"\${test_path}\" \"\$@\" -v --junitxml=\"tests/\${result_file}\"
    " bash "$test_path" "$result_file" "${pytest_args[@]}"

  # Stream container logs in background.
  docker logs -f "$container_name" &
  logs_pid=$!

  # Background `docker wait` + bash `wait` (interruptible by signals).
  docker wait "$container_name" > "$docker_wait_file" &
  wait_pid=$!
  wait $wait_pid 2>/dev/null
  local wait_status=$?
  wait_pid=""

  # If interrupted by signal, trap already handled cleanup.
  if [ $wait_status -gt 128 ]; then
    kill $logs_pid 2>/dev/null || true
    exit 130
  fi

  DOCKER_EXIT=$(cat "$docker_wait_file" 2>/dev/null) || DOCKER_EXIT=1
  rm -f "$docker_wait_file"

  # Stop following logs.
  kill $logs_pid 2>/dev/null || true
  wait $logs_pid 2>/dev/null || true
  logs_pid=""

  if [ $DOCKER_EXIT -eq 0 ]; then
    echo "🟢 Docker container completed successfully"
  else
    echo "🟠 Docker container failed (exit $DOCKER_EXIT), but continuing to copy results..."
  fi

  echo "::group::Copy results"
  # The checkout is bind-mounted, so everything the run wrote under tests/ is already on the host.
  local host_tests="${volume_mount_source}/tests"
  if [ -f "${host_tests}/${result_file}" ]; then
    cp "${host_tests}/${result_file}" "$reports_dir/$result_file"
  else
    echo "🔴 No test report at ${host_tests}/${result_file}; writing a failing placeholder"
    echo "<?xml version=\"1.0\" encoding=\"utf-8\"?><testsuite name=\"$container_name\" tests=\"1\" failures=\"0\" errors=\"1\" time=\"0\"><testcase classname=\"setup\" name=\"no_results_found\"><error message=\"No test results found\">The container exited without writing a report</error></testcase></testsuite>" > "$reports_dir/$result_file"
  fi
  # Per-file timings, for tools/update_test_durations.py.
  if [ -f "${host_tests}/test-durations.json" ]; then
    cp "${host_tests}/test-durations.json" "$reports_dir/test-durations.json"
  fi
  # Rendering comparison images, per-test OVRTX renderer logs and hang stack dumps: absent unless used.
  for artifact_dir in comparison-images ovrtx-logs hang-dumps; do
    if [ -d "${host_tests}/${artifact_dir}" ]; then
      cp -r "${host_tests}/${artifact_dir}" "$reports_dir/${artifact_dir}"
    fi
  done
  echo "::endgroup::"

  echo "::group::Cleanup"
  # Clean up container
  echo "🔵 Cleaning up Docker container..."
  docker rm -v "$container_name" 2>/dev/null || echo "🟠 Container cleanup failed, but continuing..."
  if [ -n "$docker_runtime_dir" ]; then
    rm -rf "$docker_runtime_dir" || echo "🟠 Docker runtime storage cleanup failed, but continuing..."
  fi
  echo "::endgroup::"

  return $DOCKER_EXIT
}

run_tests
