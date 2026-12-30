# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Plan and measure CI's Warp kernel and OVRTX driver snapshots on Linux and Windows."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

WINDOWS = os.name == "nt"
ROOT = Path(os.environ["RUNNER_TOOL_CACHE" if WINDOWS else "RUNNER_TEMP"])
CACHES = {
    "warp": ROOT / "isaaclab-warp-cache",
    "ovrtx": ROOT / "isaaclab-ovrtx-shader-cache" / ("" if WINDOWS else "kitless"),
}


def emit(target: str, **values) -> None:
    """Export step outputs or environment for subsequent steps."""
    with open(os.environ[target], "a", encoding="utf-8") as stream:
        for key, value in values.items():
            print(f"{key}={value}", file=stream)


def read_packages(text: str) -> dict[str, str]:
    """Map each ``[[package]]`` name in the lockfile to the raw text of its block.

    ``tomllib`` is unavailable on the runners' system Python, and uv writes
    ``name``/``version``/``source`` as plain single-line pairs, so the few fields
    needed here are read with a regex instead of a TOML parser.
    """
    packages = {}
    for block in re.split(r"^\[\[package\]\]$", text, flags=re.MULTILINE)[1:]:
        # The block ends at the next table header starting at column zero.
        block = re.split(r"^\[", block, flags=re.MULTILINE)[0]
        name = re.search(r'^name = "(.*)"$', block, flags=re.MULTILINE)
        if name:
            packages[name.group(1)] = block
    return packages


def keys() -> None:
    """Keep cache identities independent of PR revisions and namespace each immutable write by run."""
    env = os.environ
    platform = f"{env['RUNNER_OS']}-{env['RUNNER_ARCH']}"
    run = f"{env['GITHUB_SHA']}-{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}"
    packages = read_packages(Path("uv.lock").read_text(encoding="utf-8"))

    def version(name: str) -> str:
        return re.search(r'^version = "(.+)"$', packages[name], flags=re.MULTILINE)[1]

    collections = {}
    if env["WARP_MODE"]:
        # Warp stores the GPU target in each artifact filename. Multiple targets can share one collection.
        source = re.search(r"^source = (.*)$", packages["newton"], flags=re.MULTILINE)[1]
        revision = re.search(r"(?:rev=|#)([0-9a-f]{7,40})", source)
        if not revision and "registry" not in source:
            raise ValueError(f"Cannot identify Newton from {source!r}")
        newton = revision[1][:8] if revision else version("newton")
        versions = f"wp{version('warp-lang')}-newton{newton}-mjwarp{version('mujoco-warp')}"
        collections["warp"] = f"warp-v2-{platform}-{versions}"
    if env["OVRTX_MODE"]:
        # Driver binaries require both the GPU architecture and the exact driver.
        query = ["nvidia-smi", "--query-gpu=driver_version,compute_cap", "--format=csv,noheader"]
        driver, arch = subprocess.check_output(query, text=True).splitlines()[0].split(",")
        driver = re.sub(r"[^A-Za-z0-9._-]", "_", driver.strip())
        arch = arch.strip().replace(".", "")
        if not driver or not arch.isdigit():
            raise ValueError("Missing NVIDIA driver or GPU compute capability")
        collections["ovrtx"] = f"ovrtx-kitless-v1-{platform}-sm{arch}-drv{driver}-ovrtx{version('ovrtx')}"

    archive_path = env["PATH"]
    if WINDOWS:
        # Git's tar invokes gzip by name on the Windows runners.
        tools = Path(env["PROGRAMFILES"], "Git", "usr", "bin")
        if not (tools / "gzip.exe").is_file():
            raise FileNotFoundError(tools / "gzip.exe")
        archive_path = f"{tools}{os.pathsep}{archive_path}"
        emit("GITHUB_ENV", WARP_CACHE_PATH=CACHES["warp"], OVRTX_SHADER_CACHE_PATH=CACHES["ovrtx"])
    emit("GITHUB_ENV", GPU_ARCHIVE_PATH=archive_path)
    for name, collection in collections.items():
        path = CACHES[name]
        prefix = name.upper()
        # Never publish local files kept by an earlier PR on a persistent Windows runner.
        if WINDOWS and env[f"{prefix}_MODE"] == "save" and path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
        emit("GITHUB_OUTPUT", **{name: path, f"{name}-collection": collection})
        emit("GITHUB_ENV", **{f"{prefix}_SAVE_KEY": f"{collection}-{run}"})


def measure(restored: bool) -> None:
    """Fingerprint only publishers. A new immutable entry costs quota even if it has identical contents."""
    for name, path in CACHES.items():
        prefix = name.upper()
        mode = os.environ[f"{prefix}_MODE"]
        if not mode:
            continue
        if restored:
            hit = os.environ.get(f"{prefix}_HIT")
            print(f"{name} cache: {hit or 'miss'}")
            if not os.access(path, os.W_OK):
                raise PermissionError(path)
            if name == "ovrtx" and hit and mode == "restore" and not WINDOWS:
                emit("GITHUB_ENV", OVRTX_CACHE_SEEDED="true")
        digest = hashlib.sha256() if mode == "save" else None
        size = 0
        files = [item for item in path.rglob("*") if item.is_file()]
        for item in sorted(files):
            size += item.stat().st_size
            if digest:
                digest.update(item.relative_to(path).as_posix().encode() + b"\0")
                with item.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(chunk)
        label = "restored" if restored else "final"
        message = f"{name} cache {label}: {len(files)} files, {size / 2**20:.1f} MiB"
        print(message)
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            print(message + "\n", file=stream)
        if digest:
            if restored:
                emit("GITHUB_ENV", **{f"{prefix}_BEFORE": digest.hexdigest()})
            elif files and digest.hexdigest() != os.environ[f"{prefix}_BEFORE"]:
                emit("GITHUB_OUTPUT", **{name: path})
            elif not files:
                print(f"::warning::{name} produced no artifacts")
                if name == "ovrtx":
                    emit("GITHUB_OUTPUT", empty="true")


if __name__ == "__main__":
    if sys.argv[1] == "keys":
        keys()
    else:
        measure(sys.argv[1] == "restore")
