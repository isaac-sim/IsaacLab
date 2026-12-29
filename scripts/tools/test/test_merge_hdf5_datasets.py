# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import runpy
import sys
from pathlib import Path

import h5py
import pytest

SCRIPT = Path(__file__).parents[1] / "merge_hdf5_datasets.py"


def test_output_file_cannot_be_an_input_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Merging into one of the input files is rejected before that file is changed."""
    inputs = [tmp_path / "a.hdf5", tmp_path / "b.hdf5"]
    for path in inputs:
        with h5py.File(path, "w") as file:
            file.attrs["format_version"] = 1
            file["data/demo_0/actions"] = [[0.0]]
            file["data"].attrs["env_args"] = "{}"
    content = inputs[1].read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--input_files", *map(str, inputs), "--output_file", "b.hdf5"])

    with pytest.raises(ValueError, match="is also an input file"):
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert inputs[1].read_bytes() == content
