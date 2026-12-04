# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def _create_dataset(path: Path, format_version: int | None) -> None:
    with h5py.File(path, "w") as file:
        if format_version is not None:
            file.attrs["format_version"] = format_version
        data = file.create_group("data")
        data.attrs["env_args"] = '{"env_name": "test"}'
        demo = data.create_group("demo_0")
        demo.create_dataset("actions", data=np.zeros((1, 1), dtype=np.float32))


def _run_tool(name: str, *args: Path, check: bool = True) -> subprocess.CompletedProcess:
    tool = Path(__file__).resolve().parents[4] / "scripts" / "tools" / name
    return subprocess.run([sys.executable, tool, *args], capture_output=True, text=True, check=check)


def test_merge_preserves_dataset_format_version(tmp_path):
    """Merging keeps the inputs' format_version and rejects inputs whose versions differ."""
    current, legacy, merged = (tmp_path / f"{name}.hdf5" for name in ("current", "legacy", "merged"))
    _create_dataset(current, format_version=1)
    _create_dataset(legacy, format_version=None)

    _run_tool("merge_hdf5_datasets.py", "--input_files", current, current, "--output_file", merged)
    with h5py.File(merged, "r") as file:
        assert file.attrs["format_version"] == 1
        assert len(file["data"]) == 2

    result = _run_tool("merge_hdf5_datasets.py", "--input_files", current, legacy, "--output_file", merged, check=False)
    assert "different format_version" in result.stderr
