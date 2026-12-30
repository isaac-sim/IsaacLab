# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


import runpy
import sys
from pathlib import Path

import h5py
import pytest


@pytest.mark.unit
@pytest.mark.parametrize("hard_link", [False, True])
def test_merge_preserves_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hard_link: bool) -> None:
    """Reject a default output that names an input directly or through a hard link."""
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "merged_dataset.hdf5"
    inputs = [tmp_path / "first.hdf5", tmp_path / "second.hdf5" if hard_link else output]
    for path in inputs:
        with h5py.File(path, "w") as file:
            file.attrs["format_version"] = 1
            file.create_group("data").attrs["env_args"] = "{}"
            file["data/demo_0/actions"] = [[1.0]]
    if hard_link:
        output.hardlink_to(inputs[1])

    contents = [path.read_bytes() for path in inputs]
    script = Path(__file__).parents[1] / "merge_hdf5_datasets.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--input_files", *map(str, inputs)])
    with pytest.raises(ValueError, match="is the same file as input"):
        runpy.run_path(str(script), run_name="__main__")
    assert [path.read_bytes() for path in inputs] == contents
