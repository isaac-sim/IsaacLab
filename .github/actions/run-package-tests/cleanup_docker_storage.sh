#!/usr/bin/env bash

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

set -u

BASE_IMAGE="$1"
CLEANUP_CONTEXT="$2"

DOCKER_STORAGE_PATH="${DOCKER_STORAGE_PATH:-/var/lib/docker}"
DOCKER_CLEANUP_THRESHOLD_PERCENT="${DOCKER_CLEANUP_THRESHOLD_PERCENT:-85}"
DOCKER_AGGRESSIVE_PRUNE_UNTIL="${DOCKER_AGGRESSIVE_PRUNE_UNTIL:-24h}"
DOCKER_CONSERVATIVE_PRUNE_UNTIL="${DOCKER_CONSERVATIVE_PRUNE_UNTIL:-72h}"

get_docker_storage_usage_percent() {
    df -P "${DOCKER_STORAGE_PATH}" 2>/dev/null | awk 'NR == 2 { gsub("%", "", $5); print $5 }'
}

usage="$(get_docker_storage_usage_percent)"
if [ -z "$usage" ] && root="$(docker info --format '{{.DockerRootDir}}' 2>/dev/null)" && [ -n "$root" ]; then
    DOCKER_STORAGE_PATH="$root"
    echo "[${CLEANUP_CONTEXT}] Using Docker root from docker info: ${DOCKER_STORAGE_PATH}"
    usage="$(get_docker_storage_usage_percent)"
fi

# Pin an existing base image during pruning without ever pulling it.
if pin="$(docker create --pull=never "$BASE_IMAGE" true 2>/dev/null)"; then
    trap 'docker rm -v "$pin" >/dev/null 2>&1 || true' EXIT
fi

echo "[${CLEANUP_CONTEXT}] Docker storage before cleanup: ${usage:-unknown}%"
until_age="$DOCKER_CONSERVATIVE_PRUNE_UNTIL"
if [ -n "$usage" ] && [ "$usage" -ge "$DOCKER_CLEANUP_THRESHOLD_PERCENT" ]; then
    until_age="$DOCKER_AGGRESSIVE_PRUNE_UNTIL"
    docker container prune -f --filter "until=$until_age" || true
    docker builder prune -a -f --filter "until=$until_age" || true
fi
docker image prune -a -f --filter "until=$until_age" || true
# Removing stopped containers also releases their anonymous volumes.
echo "[${CLEANUP_CONTEXT}] Removing Docker volumes no container is using."
docker volume prune -f || true

remaining="$(get_docker_storage_usage_percent)"
echo "[${CLEANUP_CONTEXT}] Docker storage after cleanup: ${remaining:-unknown}%"
if [ "$CLEANUP_CONTEXT" = pre-test-cleanup ]; then
    if [ -z "$remaining" ]; then
        echo "::error::Could not determine Docker storage usage after cleanup. Check the runner's Docker storage path." >&2
        exit 1
    fi
    if [ "$remaining" -ge "$DOCKER_CLEANUP_THRESHOLD_PERCENT" ]; then
        echo "::error::Docker storage remains at ${remaining}% after cleanup. The runner needs more free space." >&2
        exit 1
    fi
fi
