# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ray Tune trials find and report the TensorBoard scalars of their trainer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest

from isaaclab.paths import ISAACLAB_ROOT

pytestmark = pytest.mark.unit


@pytest.fixture
def tuner(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The Ray Tune script, loaded as a module."""
    pytest.importorskip("ray.tune", exc_type=ImportError)
    pytest.importorskip("optuna")
    ray_dir = ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "ray"
    # The scripts import their sibling util module directly; isolate that name from other tests.
    for name in ("util", "tuner"):
        spec = importlib.util.spec_from_file_location(name, ray_dir / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    return sys.modules["tuner"]


def test_trial_reads_metrics_from_the_run_folder_its_trainer_prints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], tuner: ModuleType
) -> None:
    """A trial finds the metrics of an RL-Games training from the trainer's console output alone."""
    pytest.importorskip("rl_games")
    from isaaclab_rl.entrypoints import run_train_cli
    from isaaclab_rl.entrypoints.backends import train_rl_games

    class ReachedEnvironmentCreation(Exception):
        """Ends the training once the run folder exists and has been printed."""

    agent_cfg = {"params": {"seed": 0, "config": {"name": "cartpole"}}}
    for name in ("launch_simulation", "show_run_summary", "apply_env_overrides", "dump_train_configs"):
        monkeypatch.setattr(train_rl_games, name, mock.MagicMock())
    monkeypatch.setattr(train_rl_games, "resolve_task_config", lambda *_: (mock.MagicMock(), agent_cfg))
    monkeypatch.setattr(train_rl_games, "create_isaaclab_env", mock.Mock(side_effect=ReachedEnvironmentCreation))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ReachedEnvironmentCreation):
        run_train_cli(["--rl_library", "rl_games", "--task", "Isaac-Cartpole", "--device", "cpu"])
    (tmp_path / "console.txt").write_text(capfd.readouterr().out, encoding="utf-8")
    (run_dir,) = (tmp_path / "logs" / "rl_games" / "cartpole").iterdir()
    _write_score(run_dir, 0, 42.0)

    # Replay the trainer's console output as the job of a trial.
    (tmp_path / "trainer.py").write_text("print(open('console.txt', encoding='utf-8').read())")
    monkeypatch.setattr(tuner, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(tuner.util.ray, "get_runtime_context", mock.MagicMock())
    worker = object.__new__(tuner.IsaacLabTuneTrainable)
    worker.invoke_cmd = f'"{sys.executable}" trainer.py'
    worker.experiment = worker.proc = worker.data = None
    while not (result := worker.step())["done"]:
        pass
    assert result == {"score": 42.0, "done": True}


def test_completed_trial_reports_metrics_written_between_polls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tuner: ModuleType
) -> None:
    """A trainer that exits between polls still contributes its last reward to Tune."""
    # Model a trainer that finishes during the polling sleep, after its previous report.
    process = SimpleNamespace(returncode=None)

    def finish_training(_delay: float):
        _write_score(tmp_path, 1, 42.0)
        process.returncode = 0

    monkeypatch.setattr(tuner.util, "experiment_running", lambda proc: proc.returncode is None)
    monkeypatch.setattr(tuner, "sleep", finish_training)
    worker = object.__new__(tuner.IsaacLabTuneTrainable)
    worker.experiment = {}
    worker.proc = process
    worker.data = {"score": 1.0, "done": False}
    worker.tensorboard_logdir = str(tmp_path)

    _write_score(tmp_path, 0, 1.0)
    assert worker.step() == {"score": 42.0, "done": True}


def _write_score(run_dir: Path, step: int, score: float) -> None:
    """Append a score to the TensorBoard log of a run folder."""
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    writer = EventFileWriter(str(run_dir))
    writer.add_event(Event(step=step, summary=Summary(value=[Summary.Value(tag="score", simple_value=score)])))
    writer.close()
