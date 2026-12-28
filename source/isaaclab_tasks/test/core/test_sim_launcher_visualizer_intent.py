# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Preset composition selects concrete viewers before any process runtime starts."""

import argparse
import sys
from types import SimpleNamespace

import pytest
from isaaclab_newton.physics import NewtonCfg
from isaaclab_ov.renderers import OVRTXRendererCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from isaaclab_visualizers.rerun import RerunBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.sim import SimulationCfg
from isaaclab.visualizers import VisualizerCfg, WindowCfg

import isaaclab_tasks.utils as task_utils
from isaaclab_tasks.utils import resolve_presets, resolve_task_config, setup_preset_cli
from isaaclab_tasks.utils.hydra import register_task
from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg


@pytest.mark.parametrize("selection", ["newton", "newton_gl", "rerun", "viser", "rerun,newton_gl"])
def test_visualizer_aliases_compose_the_same_task(selection, monkeypatch, recwarn):
    """All selector spellings compose cameras and viewers before runtime selection, without a deprecation warning."""
    monkeypatch.setitem(sys.modules, "ovrtx", SimpleNamespace(register_schema_paths=lambda: None))
    options = (
        ["physics=newton_mjwarp", "renderer=newton_warp", f"visualizer={selection}"],
        ["--physics", "newton_mjwarp", "--renderer", "newton_warp", "--viz", selection],
        ["--physics=newton_mjwarp", "--renderer=newton_warp", "--visualizer", selection],
    )
    for option in options:
        parser = argparse.ArgumentParser()
        sim_launcher.add_launcher_args(parser)
        args, remaining = setup_preset_cli(parser, option)
        cfg, _ = resolve_task_config("Isaac-Cartpole-Camera-Direct", "", overrides=remaining)
        physics, renderer = cfg.sim.physics, cfg.scene.tiled_camera.renderer_cfg
        expected = [name.replace("newton_gl", "newton") for name in selection.split(",")]
        assert not {"physics", "renderer"}.intersection(vars(args))
        assert not vars(args).get("visualizer")
        assert not [w for w in recwarn if issubclass(w.category, FutureWarning) and "newton_gl" in str(w.message)]
        with sim_launcher.launch_simulation(cfg, args):
            assert [viewer.backend.visualizer_type for viewer in cfg.sim.visualizer_cfgs] == expected
            assert all(viewer.eye == (20.0, 20.0, 20.0) for viewer in cfg.sim.visualizer_cfgs)
        assert cfg.sim.physics is physics and isinstance(physics, NewtonCfg)
        assert cfg.scene.tiled_camera.renderer_cfg is renderer and renderer.renderer_type == "newton_warp"


def test_visualizer_preset_preserves_custom_settings_and_validates_selection(monkeypatch):
    """Preset selection preserves declared settings; physics aliases do not also select a viewer."""
    assert not hasattr(task_utils, "launch_simulation")
    for task in (
        "Isaac-Reorient-Cube-Allegro",
        "Isaac-Reorient-Cube-Allegro-Direct",
        "Isaac-Reorient-Cube-Shadow-Camera-Direct",
    ):
        cfg, _ = resolve_task_config(task, "", play_mode=True, overrides=["visualizer=newton"])
        assert [viewer.backend.visualizer_type for viewer in cfg.sim.visualizer_cfgs] == ["newton"]
        assert all(viewer.focal_length == 35.0 for viewer in cfg.sim.visualizer_cfgs)
        with pytest.warns(FutureWarning, match="visualizer=none"):
            cfg, _ = resolve_task_config(task, "", play_mode=True, overrides=["visualizer=none"])
        configs = sim_launcher.validate_launch(cfg)
        assert not next(node for node in configs if isinstance(node, SimulationCfg)).visualizer_cfgs
    cfg = SimulationCfg(
        physics=NewtonCfg(),
        device="cpu",
        visualizer_cfgs=VisualizerCfg(max_visible_envs=16, backend=MultiBackendVisualizerCfg()),
    )
    viewer = cfg.visualizer_cfgs
    viewer.backend.newton_gl.particle_color = (0.1, 0.2, 0.3)
    args = argparse.Namespace(visualizer="newton", max_visible_envs=3)
    cfg = resolve_presets(cfg, overrides={"visualizer_cfgs.backend": args.visualizer})
    assert isinstance(viewer.backend, NewtonGLBackendCfg)
    with sim_launcher.launch_simulation(cfg, args):
        assert cfg.visualizer_cfgs == [viewer]
        assert viewer.backend.particle_color == (0.1, 0.2, 0.3)
        assert viewer.max_visible_envs == 3
    assert args.visualizer == "newton"

    for selection in ("default", []):
        cfg.visualizer_cfgs = VisualizerCfg(backend=MultiBackendVisualizerCfg())
        cfg = resolve_presets(cfg, overrides={"visualizer_cfgs.backend": selection})
        with sim_launcher.launch_simulation(cfg):
            assert cfg.visualizer_cfgs == []

    with pytest.raises(ValueError, match="Unknown preset"):
        resolve_presets(MultiBackendVisualizerCfg(), overrides={"": "missing"})
    rtx = resolve_presets(MultiBackendVisualizerCfg(), overrides={"": "newton_rtx"})
    assert isinstance(rtx, NewtonGLBackendCfg) and rtx.initial_renderer == "rtx"
    viewer = resolve_presets(MultiBackendVisualizerCfg(), overrides={"": "newton"})
    assert isinstance(viewer, NewtonGLBackendCfg)
    assert isinstance(resolve_presets(MultiBackendVisualizerCfg(), overrides={"": "newton_gl"}), NewtonGLBackendCfg)

    viewer = VisualizerCfg(max_visible_envs=3, backend=viewer)
    other = VisualizerCfg(max_visible_envs=5, backend=NewtonGLBackendCfg())
    windows = [WindowCfg(size=(640, 480)), WindowCfg(size=(800, 600))]
    for declaration, overrides, expected in (
        ([viewer, other], ["visualizer=newton"], [viewer, other]),
        (
            VisualizerCfg(max_visible_envs=3, backend=[viewer.backend, RerunBackendCfg()]),
            ["visualizer=newton"],
            [viewer],
        ),
        (
            VisualizerCfg(max_visible_envs=3, backend=MultiBackendVisualizerCfg(newton_gl=viewer.backend)),
            ["visualizer=rerun", "env.sim.visualizer_cfgs.backend=newton"],
            [viewer],
        ),
        (
            [VisualizerCfg(window=window, backend=MultiBackendVisualizerCfg()) for window in windows],
            ["visualizer=newton,rerun"],
            [VisualizerCfg(window=window, backend=[NewtonGLBackendCfg(), RerunBackendCfg()]) for window in windows],
        ),
    ):
        env_cfg = SimpleNamespace(sim=SimulationCfg(physics=NewtonCfg(), visualizer_cfgs=declaration))
        monkeypatch.setattr("isaaclab_tasks.utils.parse_cfg.load_cfg_from_registry", lambda *_: env_cfg)
        resolved, _, _ = register_task("Test", None, overrides=overrides)
        selected = resolved.sim.visualizer_cfgs
        selected = selected if isinstance(selected, list) else [selected]
        assert selected == expected


def test_omitting_viz_keeps_configured_viewers_inactive():
    parser = argparse.ArgumentParser()
    sim_launcher.add_launcher_args(parser)
    args, overrides = setup_preset_cli(parser, [])
    assert not overrides
    cfg = SimulationCfg(visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg(initial_renderer="rtx")))
    preview, *_ = sim_launcher.validate_launch(cfg, args)
    assert preview.visualizer_cfgs == []
    assert cfg.visualizer_cfgs.backend.initial_renderer == "rtx"
    with pytest.raises(SystemExit):
        setup_preset_cli(parser, ["--viz", "newton", "visualizer=viser"])


def test_launch_simulation_uses_configured_viewers(monkeypatch):
    """Only the launch that includes the renderer registers OVRTX schemas."""
    launches = []
    monkeypatch.setitem(sys.modules, "ovrtx", SimpleNamespace(register_schema_paths=lambda: launches.append("ovrtx")))
    sim_cfg = SimulationCfg(
        physics=NewtonCfg(),
        visualizer_cfgs=[VisualizerCfg(backend=RerunBackendCfg()), VisualizerCfg(backend=NewtonGLBackendCfg())],
    )
    cfg = SimpleNamespace(sim=sim_cfg, renderer=OVRTXRendererCfg())
    args = argparse.Namespace(max_visible_envs=3)
    with sim_launcher.launch_simulation(cfg, args):
        assert launches == ["ovrtx"]
        assert all(viewer.max_visible_envs == 3 for viewer in sim_cfg.visualizer_cfgs)

    monkeypatch.setattr(sim_launcher, "resolve_python_logging_level", lambda _: 42)
    levels = []
    monkeypatch.setattr(sim_launcher, "apply_python_logging_level", levels.append)
    with sim_launcher.launch_simulation(SimulationCfg(physics=NewtonCfg()), {}):
        pass
    assert levels == [42]
    assert len(launches) == 1
