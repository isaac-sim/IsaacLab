# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the launcher arguments :func:`~isaaclab.app.add_launcher_args` registers and the launch resolves.

No runtime is started: launch decisions are checked through :func:`~isaaclab.app.validate_launch`.
"""

import argparse
from types import SimpleNamespace

import pytest
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import add_launcher_args
from isaaclab.physics import PhysicsCfg
from isaaclab.renderers import RendererCfg
from isaaclab.sim import SimulationCfg


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        pytest.param(["--kit_args", "--foo=/bar"], ["--kit_args=--foo=/bar"], id="space-separated-option-like"),
        pytest.param(["--kit_args=--foo=/bar"], ["--kit_args=--foo=/bar"], id="equals-attached"),
        # a token containing a space cannot be mistaken for an option by argparse
        pytest.param(["--kit_args", "--foo=/bar --baz=1"], ["--kit_args", "--foo=/bar --baz=1"], id="value-with-space"),
        pytest.param(["--kit_args", "foo.txt"], ["--kit_args", "foo.txt"], id="non-option-value"),
        # argparse should still report the missing value normally
        pytest.param(
            ["--task", "Isaac-Cartpole-Direct", "--kit_args"],
            ["--task", "Isaac-Cartpole-Direct", "--kit_args"],
            id="trailing",
        ),
        pytest.param(
            ["--kit_args", "--foo=/a", "--task", "X", "--kit_args", "--bar=/b"],
            ["--kit_args=--foo=/a", "--task", "X", "--kit_args=--bar=/b"],
            id="multiple-occurrences",
        ),
        pytest.param(
            ["--task", "X", "--kit_args", "--foo=/bar", "--num_envs", "16"],
            ["--task", "X", "--kit_args=--foo=/bar", "--num_envs", "16"],
            id="surrounding-tokens",
        ),
    ],
)
def test_fuse_kit_args(argv: list[str], expected: list[str]):
    """Fuse only ``--kit_args`` pairs whose value argparse would mistake for an option."""
    assert sim_launcher.fuse_kit_args(argv) == expected


def test_add_launcher_args_registers_every_launcher_option():
    """Every launcher option is a command-line option."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)

    names = ("livestream", "device", "visualizer", "experience", "deterministic", "kit_args", "max_visible_envs")
    for name in names:
        assert parser._option_string_actions[f"--{name}"]


@pytest.mark.parametrize(
    ("configured", "options", "expected"),
    [
        ("cpu", [], "cpu"),
        ("cuda:1", [], "cuda:1"),
        ("cuda:1", ["--device", "cpu"], "cpu"),
        ("cpu", ["--device", "cuda:1"], "cuda:1"),
        ("cpu", {"device": "cuda:1"}, "cuda:1"),
    ],
)
def test_device_selection_preserves_task_defaults_and_explicit_overrides(monkeypatch, configured, options, expected):
    """Only an explicit CLI or programmatic device overrides the task, including repeated preparation."""
    monkeypatch.setattr(sim_launcher.sys, "platform", "linux")
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = vars(parser.parse_args(options)) if isinstance(options, list) else options
    cfg = SimulationCfg(physics=PhysicsCfg(), device=configured)

    for _ in range(2):
        sim_launcher.validate_launch(cfg, args)
        assert cfg.device == args["device"] == expected


@pytest.mark.parametrize(
    ("platform", "distributed", "visible_gpus", "expected"),
    [("darwin", False, 0, "cpu"), ("linux", True, 4, "cuda:2"), ("linux", True, 1, "cuda:0")],
)
def test_platform_and_distributed_device_selection(monkeypatch, platform, distributed, visible_gpus, expected):
    """Platform and distributed launch requirements still override the task's default device."""
    monkeypatch.setattr(sim_launcher.sys, "platform", platform)
    monkeypatch.setattr(sim_launcher.torch.cuda, "device_count", lambda: visible_gpus)
    monkeypatch.setenv("LOCAL_RANK", "2")
    monkeypatch.setenv("JAX_LOCAL_RANK", "0")
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args([])
    args.distributed = distributed
    cfg = SimulationCfg(physics=PhysicsCfg(), device="cuda:1")

    sim_launcher.validate_launch(cfg, args)
    assert cfg.device == args.device == expected


@pytest.mark.parametrize("deprecated_arg", ["--headless", "--enable_cameras", "--cpu"])
def test_deprecated_render_flags_are_rejected(deprecated_arg: str):
    """Test that removed render flags are rejected by the parser."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)

    with pytest.raises(SystemExit):
        parser.parse_args([deprecated_arg])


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


def test_visualizer_csv_does_not_swallow_hydra_overrides():
    parser = argparse.ArgumentParser(add_help=False)
    add_launcher_args(parser)

    args, hydra_args = parser.parse_known_args(
        ["--visualizer", "kit,newton_gl,rerun,viser", "presets=newton_mjwarp", "env.episode_length=10"]
    )

    assert args.visualizer == ["kit", "newton_gl", "rerun", "viser"]
    assert hydra_args == ["presets=newton_mjwarp", "env.episode_length=10"]


def test_physics_selector_preserves_matching_configs_and_replaces_other_selections() -> None:
    """Root and nested physics selections preserve matching settings and replace other backends or solvers."""
    configs, kit_sources = sim_launcher.validate_launch(PhysicsCfg(), {"physics": "newton_vbd"})

    (physics_cfg,) = [cfg for cfg in configs if isinstance(cfg, PhysicsCfg)]
    assert isinstance(physics_cfg, NewtonCfg)
    assert isinstance(physics_cfg.solver_cfg, VBDSolverCfg)
    assert not kit_sources

    for physics, selector, replacement in (
        (OvPhysxCfg(enable_enhanced_determinism=True, gpu_max_rigid_contact_count=123456), "physx", None),
        (NewtonCfg(num_substeps=4), "newton_mjwarp", None),
        (NewtonCfg(solver_cfg=VBDSolverCfg(), num_substeps=4), "newton_vbd", None),
        (NewtonCfg(), "physx", OvPhysxCfg()),
        (NewtonCfg(num_substeps=4), "newton_vbd", NewtonCfg(solver_cfg=VBDSolverCfg())),
    ):
        cfg = SimulationCfg(physics=physics, device="cpu")
        expected = (physics if replacement is None else replacement).to_dict()
        sim_launcher.validate_launch(cfg, {"physics": selector})
        assert cfg.physics.to_dict() == expected


def test_livestream_rejects_invalid_environment_value(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LIVESTREAM", "3")

    with pytest.raises(ValueError, match="Invalid livestream mode: 3"):
        sim_launcher.validate_launch(PhysicsCfg(), {})


def test_selection_rejects_negative_max_visible_envs():
    with pytest.raises(ValueError, match="non-negative"):
        sim_launcher.validate_launch(PhysicsCfg(), {"visualizer": ["viser"], "max_visible_envs": -5})


def test_validation_does_not_import_runtime_launchers():
    """Validation accepts a backend whose launcher is not installed; only a launch imports the launcher."""
    renderer = RendererCfg()
    renderer.launcher_type = "_isaaclab_missing_backend.app:Launcher"
    cfg = SimpleNamespace(sim=SimulationCfg(physics=PhysicsCfg(), device="cpu"), renderer=renderer)

    configs, kit_sources = sim_launcher.validate_launch(cfg, {})
    assert any(node is renderer for node in configs)
    assert not kit_sources
    with pytest.raises(ModuleNotFoundError) as error, sim_launcher.launch_simulation(cfg):
        pytest.fail("A launch whose launcher is not installed reached user code")
    assert error.value.name == "_isaaclab_missing_backend"


@pytest.mark.parametrize(
    "value, expected",
    [("none", []), ("kit, newton_gl", ValueError), ("none,kit", ValueError)],
    ids=["none-is-no-selection", "spaces", "none-with-others"],
)
def test_visualizer_selection_validates_names(value: str, expected):
    cfg = SimulationCfg(physics=PhysicsCfg(), device="cpu")
    if expected is ValueError:
        with pytest.raises(ValueError, match="Invalid visualizer selection"):
            sim_launcher.validate_launch(cfg, {"visualizer": value})
    else:
        sim_launcher.validate_launch(cfg, {"visualizer": value})
        assert cfg.visualizer_cfgs == expected
