# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Standalone launcher argument and lifecycle contracts."""

import argparse

import pytest

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import add_launcher_args
from isaaclab.physics import PhysicsCfg
from isaaclab.sim import SimulationCfg


def test_visualizer_alias_parsing(monkeypatch):
    """Test that --viz alias maps to visualizer values."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)

    args = parser.parse_args(["--viz", "newton,rerun"])
    assert args.visualizer_explicit is True
    cfg = SimulationCfg(device="cpu")
    sim_launcher.validate_launch(cfg, args)
    assert [viewer.backend.visualizer_type for viewer in cfg.visualizer_cfgs] == ["newton", "rerun"]


@pytest.mark.parametrize(
    "deprecated_arg", ["--headless", "--enable_cameras", "--cpu", "--xr", "--livestream", "--kit_args", "--experience"]
)
def test_deprecated_render_flags_are_rejected(deprecated_arg: str, capsys: pytest.CaptureFixture):
    """Test that removed render flags are not registered with the parser."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)

    with pytest.raises(SystemExit):
        parser.parse_args([deprecated_arg])
    assert f"unrecognized arguments: {deprecated_arg}" in capsys.readouterr().err


def test_help_on_parser_with_required_positionals(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
    """Launcher arguments reach the help output of a script that takes required positionals.

    ``add_launcher_args`` probes the command line to check for name collisions. That probe
    exits when a required argument is missing, which is the case for every tool script invoked
    with ``--help``, so it must not take the parser down before the arguments are added.
    """
    monkeypatch.setattr("sys.argv", ["convert_urdf.py", "--help"])
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")

    add_launcher_args(parser)

    # the probe's own usage line must not leak to stderr ahead of the real help output
    assert capsys.readouterr().err == ""
    assert "--visualizer" in parser._option_string_actions
    assert "--device" in parser._option_string_actions

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--help"])
    assert excinfo.value.code == 0
    assert "launcher arguments" in capsys.readouterr().out


def test_physics_selector_selects_core_vbd():
    from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg

    with sim_launcher.launch_simulation(PhysicsCfg(), {"physics": "newton_vbd"}) as physics_cfg:
        assert isinstance(physics_cfg, NewtonCfg)
        assert isinstance(physics_cfg.solver_cfg, VBDSolverCfg)


def test_selection_rejects_negative_max_visible_envs():
    with pytest.raises(ValueError, match="non-negative"):
        with sim_launcher.launch_simulation(PhysicsCfg(), {"visualizer": ["viser"], "max_visible_envs": -5}):
            pass


def test_visualizer_csv_does_not_swallow_hydra_overrides():
    parser = argparse.ArgumentParser(add_help=False)
    sim_launcher.add_launcher_args(parser)

    args, hydra_args = parser.parse_known_args(
        ["--visualizer", "newton_gl,rerun,viser", "presets=newton_mjwarp", "env.episode_length=10"]
    )

    assert args.visualizer == ["newton_gl", "rerun", "viser"]
    assert hydra_args == ["presets=newton_mjwarp", "env.episode_length=10"]
