# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Invariants asserted against a *built* container image.

CI runs them inside the image while building it (the ``verify`` stage of ``Dockerfile.base``),
with ``ISAACLAB_TEST_IN_IMAGE=1``. Against an image already built, name it with ``IMAGE_TAG``::

    IMAGE_TAG=isaac-lab-base:latest pytest docker/test/test_image_invariants.py

With neither set, the tests skip so a plain ``pytest docker/test`` stays green.
"""

from __future__ import annotations

import os
import subprocess

import pytest

IMAGE_TAG = os.environ.get("IMAGE_TAG", "")
IN_IMAGE = os.environ.get("ISAACLAB_TEST_IN_IMAGE") == "1"


def _in_image(script: str) -> str:
    """Run ``script`` with bash inside the image under test and return its stdout."""
    command = ["bash", "-lc", script]
    if not IN_IMAGE:
        command = ["docker", "run", "--rm", "--entrypoint", "bash", IMAGE_TAG, "-lc", script]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


@pytest.fixture(autouse=True)
def _require_image():
    if not (IN_IMAGE or IMAGE_TAG):
        pytest.skip("no image to assert against: set IMAGE_TAG, or run inside one with ISAACLAB_TEST_IN_IMAGE=1")


def test_no_prebundled_package_lost_its_entry_point():
    """A dangling ``__init__.py`` in a prebundle stops Isaac Sim extensions loading.

    Isaac Sim shares prebundled packages between extensions as per-file symlinks, so deleting
    or replacing one strands every symlink into it. #6329 added this invariant to the pip
    install path after nvbugs 6343978, where it cost 438 error lines and 14 failed extensions.
    The images now install with ``uv sync``, which never calls that code, so assert it here.

    Only ``__init__.py`` is fatal: the shipped image already carries dangling submodules and
    ``.pyi`` stubs that no extension imports - 41 of them, against develop's 48 - mostly
    generated protobuf stubs inside an Omniverse extension's own prebundle.
    """
    broken = _in_image(
        'find /isaac-sim \\( -path "*pip_prebundle*" -o -path "*/omni.warp.core*/*" \\) '
        '-xtype l -name "__init__.py" -print'
    ).strip()
    assert not broken, "prebundled packages lost their entry point:\n" + broken


def test_kit_links_into_nvidia_prebundle_resolve():
    """Kit's shared CUDA 12 files stay reachable after the CUDA 13 redirect."""
    dangling = _in_image('find /isaac-sim -xtype l -lname "*pip_prebundle/nvidia/*" -print').strip()
    assert not dangling, "Kit links into the NVIDIA prebundle are dangling:\n" + dangling


def test_kit_nvrtc_builtins_can_be_loaded():
    """RTX's CUDA 12 library remains loadable after installing the CUDA 13 Torch stack."""
    _in_image(
        "${VIRTUAL_ENV}/bin/python - <<'PY'\n"
        "import ctypes\n"
        "from pathlib import Path\n"
        "libraries = list(Path('/isaac-sim/extscache').glob('omni.hydra.rtx-*/bin/deps/libnvrtc-builtins.so'))\n"
        "assert libraries, 'Kit NVRTC builtins library not found'\n"
        "for library in libraries:\n"
        "    ctypes.CDLL(str(library))\n"
        "PY"
    )


def test_kit_prebundle_loads_the_environments_torch():
    """Kit's import paths expose the installed Torch and its matching native dependencies."""
    _in_image(
        "/isaac-sim/python.sh - <<'PY'\n"
        "import os\n"
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path[:0] = ['/isaac-sim/extsDeprecated/omni.isaac.ml_archive/pip_prebundle',\n"
        "                 '/isaac-sim/exts/isaacsim.pip.nv/pip_prebundle']\n"
        "import torch\n"
        "assert Path(torch.__file__).resolve().is_relative_to(Path(os.environ['VIRTUAL_ENV']))\n"
        "PY"
    )


def test_carb_env_shim_is_preloaded():
    """Isaac Sim images preload the Carbonite env shim so containers honour carb env overrides."""
    preloads = _in_image("cat /etc/ld.so.preload")
    assert "libcarb.env.shim.so" in preloads, "carb env shim missing from /etc/ld.so.preload:\n" + preloads


def test_runtime_user_is_not_root():
    """The image runs as its non-root user by default; CI bind mounts and the published image rely on it."""
    assert _in_image("id -u").strip() != "0"
