#!/usr/bin/env bash
# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail
if [[ $(id -u) == 0 ]]; then
    echo "::error::Run GPU tests as an unprivileged runner user."
    exit 1
fi

# Reuse uv's download cache, but never the environment or installed sources of another job.
root=$(mktemp -d "${RUNNER_TEMP:?}/isaaclab.XXXXXXXX")
export UV_PROJECT_ENVIRONMENT="$root/venv" UV_HTTP_RETRIES=12
export VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"
export PATH="$VIRTUAL_ENV/bin:$PATH"
uv venv --python 3.12 --seed "$VIRTUAL_ENV"
# egl-probe builds from source and invokes CMake during uv sync.
uv pip install --python "$VIRTUAL_ENV/bin/python" cmake==3.31.10
uv sync --frozen --inexact --extra all --extra importers --extra test --extra optix \
    --extra fovi --extra leapp --extra mimic --extra newton-neural --extra teleop --extra tetrahedralization \
    --no-install-package imageio-ffmpeg
python - <<'PY'
import importlib.metadata as metadata
import importlib.util

for name in ("isaacsim-asset-isolated", "ovphysx", "ovrtx", "viser", "rerun-sdk"):
    metadata.version(name)
assert "isaacsim" not in {dist.name.lower() for dist in metadata.distributions()}
assert importlib.util.find_spec("imageio_ffmpeg") is None
PY

if [[ "${CUROBO:-false}" == true ]]; then
    # Install the compiler outside the venv so its headers and libraries don't
    # replace Torch's runtime packages or require a system-wide CUDA toolkit.
    python -c 'import torch; assert torch.version.cuda == "13.0", torch.version.cuda'
    uv pip install --target "$root/cuda" nvidia-cuda-nvcc==13.0.88 nvidia-cuda-crt==13.0.88 \
        nvidia-nvvm==13.0.88 nvidia-cuda-runtime==13.0.96 nvidia-cuda-cccl==13.0.85
    export CUDA_HOME="$root/cuda/nvidia/cu13" TORCH_CUDA_ARCH_LIST=8.0+PTX
    export PATH="$CUDA_HOME/bin:$PATH"
    ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
    # Install the SCM backend before uv reads metadata. Otherwise a concurrent
    # dependency install can change the version between metadata and wheel builds.
    uv pip install --python "$VIRTUAL_ENV/bin/python" setuptools "setuptools-scm>=6.2" wheel ninja
    git init -q "$root/curobo"
    git -C "$root/curobo" fetch --depth 1 https://github.com/NVlabs/curobo.git ebb71702f3f70e767f40fd8e050674af0288abe8
    git -C "$root/curobo" checkout --detach FETCH_HEAD
    uv pip install --python "$VIRTUAL_ENV/bin/python" --no-build-isolation "$root/curobo"
fi

{
    echo "VIRTUAL_ENV=$VIRTUAL_ENV"
    echo "UV_PROJECT_ENVIRONMENT=$VIRTUAL_ENV"
    echo "UV_NO_SYNC=1"
    echo "ISAACLAB_PATH=$PWD"
} >> "$GITHUB_ENV"
echo "$VIRTUAL_ENV/bin" >> "$GITHUB_PATH"
