# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Ray Tune completion reports the trainer's final TensorBoard scalars."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from isaaclab.paths import ISAACLAB_ROOT

pytestmark = [pytest.mark.unit, pytest.mark.kitless]


def test_completed_trial_reports_metrics_written_between_polls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A trainer that exits between polls still contributes its last reward to Tune."""
    pytest.importorskip("ray.tune", exc_type=ImportError)
    pytest.importorskip("optuna")
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    ray_dir = ISAACLAB_ROOT / "scripts" / "reinforcement_learning" / "ray"
    # The scripts import their sibling util module directly; isolate that name from other tests.
    for name in ("util", "tuner"):
        spec = importlib.util.spec_from_file_location(name, ray_dir / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    tuner = sys.modules["tuner"]

    writer = EventFileWriter(str(tmp_path))

    def write_score(step: int, score: float):
        writer.add_event(Event(step=step, summary=Summary(value=[Summary.Value(tag="score", simple_value=score)])))
        writer.flush()

    # Model a trainer that finishes during the polling sleep, after its previous report.
    process = SimpleNamespace(returncode=None)

    def finish_training(_delay: float):
        write_score(1, 42.0)
        writer.close()
        process.returncode = 0

    monkeypatch.setattr(tuner.util, "experiment_running", lambda proc: proc.returncode is None)
    monkeypatch.setattr(tuner, "sleep", finish_training)
    worker = object.__new__(tuner.IsaacLabTuneTrainable)
    worker.experiment = {}
    worker.proc = process
    worker.data = {"score": 1.0, "done": False}
    worker.tensorboard_logdir = str(tmp_path)

    try:
        write_score(0, 1.0)
        assert worker.step() == {"score": 42.0, "done": True}
    finally:
        writer.close()
