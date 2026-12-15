#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Never mount the runner checkout, credentials or Docker socket into the installer.
set -euo pipefail

base=$1
platform=$2
tag=$3
uv_image=ghcr.io/astral-sh/uv:0.12.9@sha256:8b940d3a9d65bed080436972241af2e21c84b5e8c9193f7014ed71479ee795ff
root=/workspace/isaaclab
venv=/opt/isaaclab-venv

cleanup() {
    if [[ -n "${builder:-}" ]]; then docker rm -f "$builder" >/dev/null; fi
    if [[ -n "${uv_container:-}" ]]; then docker rm -f "$uv_container" >/dev/null; fi
}
trap cleanup EXIT

docker pull --platform "$platform" "$base"
uv_container=$(docker create --platform "$platform" "$uv_image" /uv)
builder=$(docker create --platform "$platform" --entrypoint "" \
    -e ISAACLAB_PATH="$root" -e HOME=/home/isaaclab -e LANG=C.UTF-8 \
    -e VIRTUAL_ENV="$venv" -e UV_PROJECT_ENVIRONMENT="$venv" \
    -e UV_PYTHON=/usr/bin/python3.12 -e UV_PYTHON_PREFERENCE=only-system -e UV_NO_SYNC=1 \
    -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
    -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    -e PATH="$venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/local/sbin:/usr/bin:/usr/sbin:/bin:/sbin" \
    "$base" bash /tmp/install.sh)

for binary in uv uvx; do
    docker cp "$uv_container:/$binary" - | docker cp - "$builder:/usr/local/bin/"
done
docker cp "$(dirname "$0")/install.sh" "$builder:/tmp/install.sh"
git archive --prefix=workspace/isaaclab/ HEAD pyproject.toml uv.lock VERSION LICENSE LICENSE-mimic README.md \
    apps source scripts tools docs/licenses | docker cp - "$builder:/"
docker start -a "$builder"
test "$(docker inspect -f '{{.State.ExitCode}}' "$builder")" = 0

# Verify the snapshot before tagging it for either cache.
snapshot=$(docker commit --change 'USER isaaclab' --change "WORKDIR $root" --change 'CMD ["bash"]' "$builder")
docker run --rm "$snapshot" bash -ec '
    test "$(id -u)" = 1000
    test -w "$VIRTUAL_ENV/lib"
    test ! -e _isaac_sim
    python -c "import torch, pytest, isaaclab"
'
docker tag "$snapshot" "$tag"
