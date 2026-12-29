# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Test cases for the HDF5 dataset merge script."""

import os
import runpy
import sys
from pathlib import Path

import h5py
import pytest

pytestmark = pytest.mark.unit

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "merge_hdf5_datasets.py"


@pytest.fixture
def input_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Create two single-demo datasets, the second one at the default output path of the script."""
    monkeypatch.chdir(tmp_path)
    paths = [tmp_path / "first.hdf5", tmp_path / "merged_dataset.hdf5"]
    for path, action in zip(paths, (11, 22)):
        with h5py.File(path, "w") as file:
            file.attrs["format_version"] = 1
            file.create_group("data").attrs["env_args"] = "{}"
            file["data/demo_0/actions"] = [[action]]
    return paths


@pytest.mark.parametrize("output_kind", ["default", "absolute", "symlink", "hard_link"])
def test_output_that_is_an_input_is_rejected(
    input_files: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_kind: str
) -> None:
    """An output that points to an input is rejected and every input keeps its content."""
    output_args = []
    if output_kind != "default":
        output_file = input_files[1] if output_kind == "absolute" else tmp_path / "link.hdf5"
        if output_kind == "symlink":
            try:
                output_file.symlink_to(input_files[1])
            except OSError as error:
                pytest.skip(f"Symlinks are not available: {error}")
        elif output_kind == "hard_link":
            os.link(input_files[1], output_file)
        output_args = ["--output_file", output_file]
    contents = [path.read_bytes() for path in input_files]

    with pytest.raises(ValueError, match="is the same file as input"):
        _merge(monkeypatch, "--input_files", *input_files, *output_args)

    assert [path.read_bytes() for path in input_files] == contents


@pytest.mark.parametrize("output_exists", [False, True])
def test_separate_output_keeps_all_demos(
    input_files: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_exists: bool
) -> None:
    """A separate output holds the demos of all inputs, also when it replaces an older file."""
    output_file = tmp_path / "output.hdf5"
    if output_exists:
        output_file.write_bytes(b"old content")

    _merge(monkeypatch, "--input_files", *input_files, "--output_file", output_file)

    with h5py.File(output_file, "r") as output:
        assert [demo["actions"][0, 0] for demo in output["data"].values()] == [11, 22]


def _merge(monkeypatch: pytest.MonkeyPatch, *args: str | Path) -> None:
    monkeypatch.setattr(sys, "argv", [str(SCRIPT_PATH), *map(str, args)])
    runpy.run_path(str(SCRIPT_PATH), run_name="__main__")
