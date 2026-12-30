# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import runpy
import sys
from pathlib import Path

import pytest
import trimesh

SCRIPT = Path(__file__).parents[1] / "convert_instanceable.py"


def test_same_file_name_in_subfolders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Preserve unique paths and keep each colliding mesh in its own output directory."""
    source, output = tmp_path / "in", tmp_path / "out"
    box = trimesh.creation.box()
    for folder in (source, source / "visual", source / "collision"):
        folder.mkdir()
        box.export(folder / "link.stl")
    box.export(source / "visual" / "unique.stl")
    box.export(source / "visual" / "link.obj")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(source), str(output), "--conversion-type", "mesh"])

    runpy.run_path(str(SCRIPT))["main"]()

    for name in ("link", "visual/link.stl", "visual/link.obj", "collision/link", "unique"):
        assert (output / name / f"{Path(name).stem}.usd").is_file()
