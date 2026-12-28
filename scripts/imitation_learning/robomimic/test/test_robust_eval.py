# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).parents[1] / "robust_eval.py"


def test_results_file_keeps_every_trial(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every trial is logged below the header of the setting it was run with."""
    models = tmp_path / "models"
    models.mkdir()
    (models / "model_epoch_100.pth").touch()
    argv = [str(SCRIPT), "--input_dir", str(models), "--log_dir", str(tmp_path), "--seeds", "0", "--num_rollouts", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    for name in ("robomimic", "robomimic.utils", "robomimic.utils.file_utils", "robomimic.utils.torch_utils"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    spec = importlib.util.spec_from_file_location("robust_eval", SCRIPT)
    robust_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(robust_eval)
    robust_eval.FileUtils.policy_from_checkpoint.return_value = (None, None)
    monkeypatch.setattr(robust_eval.gym, "make", MagicMock())
    monkeypatch.setattr(robust_eval, "rollout", lambda *args: (True, {}))

    robust_eval.evaluate_models(None, None)

    lines = (tmp_path / "results_seed_0").read_text().splitlines()
    logged = [line for line in lines if line.startswith("Evaluation setting") or "] Trial " in line]
    expected = []
    for setting in robust_eval.LIGHTING_SETTINGS:
        expected.append(f"Evaluation setting: {setting}")
        expected += [f"[Model: model_epoch_100.pth] Trial {trial}: True" for trial in range(2)]
    assert logged == expected
