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
    """Only meshes whose name is used in several input folders keep their folder in the output path."""
    source, output = tmp_path / "in", tmp_path / "out"
    for folder in (source, source / "visual", source / "collision"):
        folder.mkdir()
        trimesh.creation.box((1.0, 1.0, 1.0)).export(folder / "link.stl")
    trimesh.creation.box((1.0, 1.0, 1.0)).export(source / "visual" / "unique.stl")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(source), str(output), "--conversion-type", "mesh"])

    runpy.run_path(str(SCRIPT))["main"]()

    generated = {path.parent.relative_to(output).as_posix() for path in output.rglob(".asset_hash")}
    assert generated == {"link", "visual/link", "collision/link", "unique"}
