# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the command the multi-GPU launcher builds and forwards to each rank.

These tests exercise the pure command-building logic and run without a GPU.
"""

from __future__ import annotations

import os
import re
import shlex

from isaaclab_rl.entrypoints import multigpu as train_multigpu


class TestMultiGpuCommand:
    """Tests for the forwarded multi-GPU command line."""

    def test_every_rank_receives_one_run_timestamp(self, capsys):
        def forwarded_timestamps(argv: list[str]) -> list[str]:
            assert train_multigpu.run_train_multigpu_cli(["--dry_run", "--task", "Isaac-Cartpole-Direct", *argv]) == 0
            return [token for token in shlex.split(capsys.readouterr().out) if token.startswith("--run_timestamp")]

        (generated,) = forwarded_timestamps([])
        assert re.fullmatch(r"--run_timestamp=\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", generated)
        assert forwarded_timestamps(["--run_timestamp=2026-01-02_03-04-05"]) == ["--run_timestamp=2026-01-02_03-04-05"]
        assert os.environ.get("ISAACLAB_RUN_TIMESTAMP") is None  # the launcher leaves no process state behind

    def test_dry_run_prints_shell_parsable_command(self, capsys):
        exit_code = train_multigpu.run_train_multigpu_cli(
            ["--dry_run", "--task", "Isaac-Cartpole-Direct", "env.name=a b"]
        )
        assert exit_code == 0
        printed = capsys.readouterr().out.strip()
        tokens = shlex.split(printed)
        assert "env.name=a b" in tokens
