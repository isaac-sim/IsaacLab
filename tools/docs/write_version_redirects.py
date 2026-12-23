# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Redirect a retired documentation version to matching pages in a published version."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from html import escape
from pathlib import Path


def main() -> None:
    """Write legacy HTML entry points after the target version has been built."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build_dir", type=Path)
    parser.add_argument("old_ref")
    parser.add_argument("new_ref")
    args = parser.parse_args()
    destination = args.build_dir / args.new_ref
    legacy = args.build_dir / args.old_ref
    if not (destination / "index.html").is_file():
        parser.error(f"Documentation version {args.new_ref!r} was not built; publish its Git tag first.")
    if legacy.resolve() == destination.resolve():
        parser.error("The legacy and destination versions must differ.")

    # A reused build directory may still contain the earlier branch build.
    if legacy.exists():
        shutil.rmtree(legacy)
    for page in destination.rglob("*.html"):
        output = legacy / page.relative_to(destination)
        target = Path(os.path.relpath(page, output.parent)).as_posix()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            '<!doctype html><meta charset="utf-8"><title>Page moved</title>'
            f'<noscript><meta http-equiv="refresh" content="0; url={escape(target, quote=True)}"></noscript>'
            f'<link rel="canonical" href="{escape(target, quote=True)}">'
            f"<script>location.replace({json.dumps(target)} + location.search + location.hash);</script>"
            f'<p>This page moved to <a href="{escape(target, quote=True)}">{escape(args.new_ref)}</a>.</p>',
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
