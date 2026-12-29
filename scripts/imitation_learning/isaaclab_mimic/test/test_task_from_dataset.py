# Copyright (c) 2024-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import h5py
import pytest

pytest.importorskip("isaaclab_mimic")

TASK = "Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0"


@pytest.mark.parametrize(
    ("script", "args"),
    [("annotate_demos", []), ("consolidated_demo", ["--teleop_env_index", "-1"])],
)
def test_task_name_is_read_from_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, script: str, args: list[str]
) -> None:
    """Without ``--task``, the task name stored in the input dataset is passed to ``gym.make``."""
    dataset = tmp_path / "demos.hdf5"
    with h5py.File(dataset, "w") as file:
        file.attrs["format_version"] = 1
        file["data/demo_0/actions"] = [[0.0] * 7]
        file["data"].attrs["env_args"] = json.dumps({"env_name": TASK})
    path = Path(__file__).parents[1] / f"{script}.py"
    monkeypatch.setattr(sys, "argv", [str(path), "--input_file", str(dataset), *args])
    spec = importlib.util.spec_from_file_location(script, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, script, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "launch_simulation", MagicMock(return_value=MagicMock(__exit__=lambda *_: None)))
    make = MagicMock(side_effect=InterruptedError)
    monkeypatch.setattr(module.gym, "make", make)

    with pytest.raises(InterruptedError):
        module.main()

    assert make.call_args.args == (TASK,)
