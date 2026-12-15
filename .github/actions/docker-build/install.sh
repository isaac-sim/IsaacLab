#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Runs inside the stock Ubuntu or CUDA development container.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive UV_NO_CACHE=1 UV_HTTP_RETRIES=12
cd "$ISAACLAB_PATH"
packages=(build-essential ca-certificates cmake curl git wget python3-dev python3-venv
          libegl1 libgl1 libglib2.0-0 libgomp1 libopengl0 libvulkan1 libx11-6 libxext6 libxrender1 libxt6)
if [[ "$(dpkg --print-architecture)" == arm64 ]]; then
    packages+=(libgl1-mesa-dev libopengl-dev libglx-dev libx11-dev libxcursor-dev libxi-dev libxinerama-dev libxrandr-dev)
fi
apt-get update
apt-get install -y --no-install-recommends "${packages[@]}"
rm -rf /var/lib/apt/lists/*
if command -v git-lfs; then echo "Unexpected Git LFS installation" >&2; exit 1; fi

if getent passwd ubuntu >/dev/null; then userdel -r ubuntu; fi
if getent group ubuntu >/dev/null; then groupdel ubuntu; fi
groupadd --gid 1000 isaaclab
useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash isaaclab

uv venv --seed "$VIRTUAL_ENV"
uv sync --frozen --inexact --extra all --extra importers --extra test --extra optix \
    --extra fovi --extra leapp --extra mimic --extra newton-neural --extra teleop --extra tetrahedralization \
    --no-install-package imageio-ffmpeg
python - <<'PY'
import importlib.metadata as metadata

for name in ("isaacsim-asset-isolated", "ovphysx", "ovrtx", "viser", "rerun-sdk"):
    metadata.version(name)
assert "isaacsim" not in {dist.name.lower() for dist in metadata.distributions()}
PY

# The cuRobo job uses the CUDA development image. Build against the locked
# Torch ABI without requiring a GPU during installation.
if [[ -n "${CUDA_VERSION:-}" ]]; then
    export CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.0+PTX
    python -c 'import os, torch; assert os.environ["CUDA_VERSION"].startswith(torch.version.cuda + ".")'
    uv pip install --python "$VIRTUAL_ENV/bin/python" setuptools wheel
    git init -q /tmp/curobo
    git -C /tmp/curobo fetch --depth 1 https://github.com/NVlabs/curobo.git ebb71702f3f70e767f40fd8e050674af0288abe8
    git -C /tmp/curobo checkout --detach FETCH_HEAD
    uv pip install --python "$VIRTUAL_ENV/bin/python" --no-build-isolation /tmp/curobo
    rm -rf /tmp/curobo
fi

# CI also runs as the host uid with supplementary group 1000.
chown -R isaaclab:isaaclab "$HOME" "$ISAACLAB_PATH" "$VIRTUAL_ENV"
chmod -R g+rwX "$VIRTUAL_ENV/lib" "$VIRTUAL_ENV/bin"
