# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Install the locked multi-GPU test environment with narrowly scoped source builds."""

import argparse
import subprocess
from pathlib import Path

import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Check the install plan without installing packages.")
    args = parser.parse_args()

    # uv's global --no-build also blocks editable Lab packages and the pinned
    # Newton source build. Require wheels for other dependencies.
    with Path("uv.lock").open("rb") as lock:
        packages = tomllib.load(lock)["package"]
    command = [
        "uv",
        "sync",
        "--locked",
        "--extra",
        "importers",
        "--extra",
        "test",
        "--extra",
        "rsl-rl",
        "--extra",
        "skrl",
    ]
    lab_source = Path("source").resolve()
    for package in packages:
        source = package["source"]
        if source.get("virtual") == "." or (
            "editable" in source and Path(source["editable"]).resolve().parent == lab_source
        ):
            continue
        # Main tracks Newton at an immutable Git revision; it has no wheel.
        if package["name"] == "newton" and source.get("git") == (
            "https://github.com/newton-physics/newton.git?rev=7fe30483f6136c5dcc8065f70ff6585f8e09a5d4"
            "#7fe30483f6136c5dcc8065f70ff6585f8e09a5d4"
        ):
            continue
        if (
            package["name"] == "idna-ssl"
            and package["version"] == "1.1.0"
            and package.get("sdist", {}).get("hash")
            == "sha256:a933e3bb13da54383f9e8f35dc4f9cb9eb9b3b78c6b36f311254d6d0d92c6c7c"
        ):
            continue
        command.extend(["--no-build-package", package["name"]])
    if args.dry_run:
        command.append("--dry-run")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
