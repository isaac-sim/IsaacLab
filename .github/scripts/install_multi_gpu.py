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

    # uv's global --no-build also blocks editable Lab packages and the source-only
    # idna-ssl release required by isaacsim-kernel. Require wheels for everything else.
    with Path("uv.lock").open("rb") as lock:
        packages = tomllib.load(lock)["package"]
    command = ["uv", "sync", "--locked", "--extra", "isaacsim", "--extra", "test", "--extra", "skrl"]
    lab_source = Path("source").resolve()
    for package in packages:
        source = package["source"]
        if source.get("virtual") == "." or (
            "editable" in source and Path(source["editable"]).resolve().parent == lab_source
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
