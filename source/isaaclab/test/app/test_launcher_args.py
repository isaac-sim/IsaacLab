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

import isaaclab.app
import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import add_launcher_args
from isaaclab.physics import PhysicsCfg
from isaaclab.renderers import RendererCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import BackendCfg, SimulationCfg
from isaaclab.visualizers import VisualizerBackendCfg


def test_add_launcher_args_registers_every_launcher_option():
    """Every launcher option is a command-line option."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)

    assert parser.parse_args([]).visualizer == []
    assert parser.parse_args(["--viz", "viser"]).visualizer == ["viser"]
    args = parser.parse_args(["--device", "cpu", "--verbose", "--info", "--deterministic", "--max_visible_envs", "3"])
    assert args.device == "cpu" and args.max_visible_envs == 3
    assert args.verbose and args.info and args.deterministic


@pytest.mark.parametrize(
    ("configured", "options", "expected"),
    [
        ("cpu", [], "cpu"),
        ("cuda:1", [], "cuda:1"),
        ("cuda:1", ["--device", "cpu"], "cpu"),
        ("cpu", ["--device", "cuda:1"], "cuda:1"),
    ],
)
def test_device_override_applies_only_when_given(configured, options, expected):
    """An omitted --device keeps the task's device; a given one overrides it."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    cfg = SimulationCfg(physics=PhysicsCfg(), device=configured)

    resolved, *_ = sim_launcher.validate_launch(cfg, vars(parser.parse_args(options)))
    assert resolved.device == expected and cfg.device == configured


def test_viewer_aliases_preserve_distinct_windows():
    sim = SimulationCfg()
    preview, *_ = sim_launcher.validate_launch(sim, {"visualizer": ["newton_gl", "newton_rtx"]})
    assert [viewer.backend.initial_renderer for viewer in preview.visualizer_cfgs] == ["opengl", "rtx"]


def test_macos_without_a_device_runs_on_the_cpu(monkeypatch):
    """macOS has no CUDA, so an omitted --device runs a CUDA task on the CPU."""
    # Only the launcher sees macOS; the rest of the process keeps loading this platform's libraries.
    monkeypatch.setattr(sim_launcher, "sys", SimpleNamespace(platform="darwin"))
    cfg = SimulationCfg(physics=PhysicsCfg(), device="cuda:0")

    with sim_launcher.launch_simulation(cfg, {"device": None}) as resolved:
        assert resolved is cfg and resolved.device == "cpu"


@pytest.mark.parametrize("deprecated_arg", ["--headless", "--enable_cameras", "--cpu"])
def test_deprecated_render_flags_are_rejected(deprecated_arg: str):
    """Test that removed render flags are rejected by the parser."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)

    with pytest.raises(SystemExit):
        parser.parse_args([deprecated_arg])


def test_help_on_parser_with_required_positionals(capsys: pytest.CaptureFixture):
    """Scripts with required positionals also show the launcher options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")

    add_launcher_args(parser)

    with pytest.raises(SystemExit) as excinfo:
        parser.parse_args(["--help"])
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    assert "--visualizer" in help_text and "--device" in help_text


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
    with sim_launcher.launch_simulation(PhysicsCfg(), {"physics": "newton_vbd", "device": "cpu"}) as physics_cfg:
        assert isinstance(physics_cfg, NewtonCfg)
        assert isinstance(physics_cfg.solver_cfg, VBDSolverCfg)

    scene = InteractiveSceneCfg(num_envs=1, env_spacing=1.0)
    sim = SimulationCfg(device="cpu", physics=NewtonCfg())
    with sim_launcher.launch_simulation((sim, scene), {"physics": "newton_vbd"}) as (resolved, resolved_scene):
        assert resolved is sim and resolved_scene is scene
        assert isinstance(resolved.physics.solver_cfg, VBDSolverCfg)

    for physics, selector, replacement in (
        (OvPhysxCfg(enable_enhanced_determinism=True, gpu_max_rigid_contact_count=123456), "physx", None),
        (NewtonCfg(num_substeps=4), "newton_mjwarp", None),
        (NewtonCfg(solver_cfg=VBDSolverCfg(), num_substeps=4), "newton_vbd", None),
        (NewtonCfg(), "physx", OvPhysxCfg()),
        (NewtonCfg(num_substeps=4), "newton_vbd", NewtonCfg(solver_cfg=VBDSolverCfg())),
    ):
        cfg = SimulationCfg(physics=physics, device="cpu")
        expected = (physics if replacement is None else replacement).to_dict()
        inputs = (cfg, cfg.physics, {"alias": cfg.physics})
        with sim_launcher.launch_simulation(inputs, {"physics": selector}) as (sim, physics, nested):
            assert sim is cfg and physics is nested["alias"] is sim.physics
            assert sim.physics.to_dict() == expected


def test_backend_configs_do_not_dispatch_launchers():
    assert not hasattr(isaaclab.app, "SimulationLauncher")
    for cfg in (BackendCfg, PhysicsCfg, VisualizerBackendCfg):
        assert not hasattr(cfg, "launcher_type")
        assert not hasattr(cfg, "prepare_launch")


def test_selection_rejects_negative_max_visible_envs():
    with pytest.raises(ValueError, match="non-negative"):
        sim_launcher.validate_launch(PhysicsCfg(), {"visualizer": ["viser"], "max_visible_envs": -5})


@pytest.mark.parametrize("backend", [BackendCfg(), RendererCfg()])
def test_launch_skips_inactive_backend_settings(backend):
    """A backend's nested implementation settings do not request a separate launch."""
    from isaaclab_ov.renderers import OVRTXRendererCfg

    backend.inactive = OVRTXRendererCfg()
    backend.class_type = "_isaaclab_missing_backend.app:Backend"
    assert sim_launcher.validate_launch(backend) == (backend,)
    with sim_launcher.launch_simulation(backend) as resolved:
        assert resolved is backend


@pytest.mark.parametrize("value", ["viser, newton_gl", "none,viser"])
def test_visualizer_selection_rejects_unknown_names(value):
    with pytest.raises(ValueError, match="Invalid visualizer selection"):
        sim_launcher.validate_launch(SimulationCfg(device="cpu"), {"visualizer": value})


def test_restricted_viewers_preserve_cli_selection_type():
    parser = argparse.ArgumentParser()
    sim_launcher.add_launcher_args(parser, visualizers=("newton",))
    assert parser.parse_args(["--viz", "newton"]).visualizer == ["newton"]
    with pytest.warns(FutureWarning, match="--viz none"):
        assert parser.parse_args(["--viz", "none"]).visualizer == []
    with pytest.raises(SystemExit):
        parser.parse_args(["--viz", "viser"])
