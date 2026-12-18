# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the ViewerCfg deprecation shim in isaaclab.envs.common.

No simulation context or Kit app required — pure Python.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import pytest

from isaaclab.envs.common import ViewerCfg, _apply_deprecated_viewer_cfg
from isaaclab.visualizers import VisualizerBackendCfg, VisualizerCfg


def test_viewer_cfg_default_no_warning():
    """ViewerCfg() with all defaults must not emit a DeprecationWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert ViewerCfg().to_dict()["cam_prim_path"] == "/OmniverseKit_Persp"
        ViewerCfg(eye=(7.5, 7.5, 7.5))


# One tuple field and one non-tuple field: the check loops over every field with these two comparisons.
@pytest.mark.parametrize("field_value", [{"eye": (1.0, 2.0, 3.0)}, {"origin_type": "env"}], ids=["eye", "origin_type"])
def test_viewer_cfg_custom_eye_warns(field_value):
    """ViewerCfg with a non-default field value must emit DeprecationWarning."""
    with pytest.warns(DeprecationWarning, match="ViewerCfg is deprecated"):
        ViewerCfg(**field_value)


def test_deprecated_viewer_camera_path_alone_is_not_forwarded():
    """A camera-path-only override leaves the configured visualizer untouched."""
    view = VisualizerCfg(backend=VisualizerBackendCfg(visualizer_type="newton"))
    original_view = view.copy()
    viewer = ViewerCfg()
    viewer.cam_prim_path = "/World/CustomCamera"
    _apply_deprecated_viewer_cfg(SimpleNamespace(viewer=viewer, sim=SimpleNamespace(visualizer_cfgs=view)))
    assert view == original_view


@pytest.mark.parametrize("case", ["forwarded", "defaults", "configured"])
def test_deprecated_viewer_forwards_only_to_unconfigured_views(case):
    """Common fields migrate once for all viewers."""
    viewer = ViewerCfg()
    if case != "defaults":
        viewer.eye, viewer.lookat = (1.0, 2.0, 3.0), (0.0, 0.0, 1.0)
    shared = VisualizerCfg()
    if case == "configured":
        shared.eye = (8.0, 0.0, 5.0)
    # Environments receive concrete viewer configs after launch has expanded backend selection.
    views = [shared.replace(backend=backend) for backend in (VisualizerBackendCfg(), VisualizerBackendCfg())]
    env_cfg = SimpleNamespace(viewer=viewer, sim=SimpleNamespace(visualizer_cfgs=views))
    _apply_deprecated_viewer_cfg(env_cfg)
    for view in views:
        if case in ("defaults", "configured"):
            assert (view.eye, view.lookat, view.window) == (shared.eye, shared.lookat, shared.window)
        else:
            assert (view.eye, view.lookat, view.window.size) == (viewer.eye, viewer.lookat, viewer.resolution)


def test_combined_visualizer_configs_translate_once_before_launch():
    """Old constructors preserve shared/backend settings and feed the same runtime configuration."""
    from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonGLVisualizerCfg, NewtonVisualizerCfg
    from isaaclab_visualizers.viser import ViserBackendCfg, ViserVisualizerCfg

    from isaaclab.app import validate_launch
    from isaaclab.physics import PhysicsCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.utils import instantiate
    from isaaclab.visualizers import WindowCfg

    cfg = SimulationCfg(
        physics=PhysicsCfg(), device="cpu",
        default_visualizer_cfg=VisualizerCfg(max_visible_envs=16, window=WindowCfg(fps=60)),
        visualizer_cfgs=[
            ViserVisualizerCfg(port=9000),
            NewtonGLVisualizerCfg(eye=(1.0, 2.0, 3.0), max_visible_envs=4, enable_shadows=False),
        ],
    )  # fmt: skip
    with pytest.warns(DeprecationWarning) as caught:
        validate_launch(cfg)
    viser, gl = cfg.visualizer_cfgs
    assert type(viser) is type(gl) is VisualizerCfg
    assert len(caught) == 3
    assert all("deprecated in Isaac Lab 3.2" in str(warning.message) for warning in caught)
    assert type(viser.backend) is ViserBackendCfg and type(gl.backend) is NewtonGLBackendCfg
    assert viser.window.fps == gl.window.fps == 60
    assert viser.max_visible_envs == 16 and gl.max_visible_envs == 4
    assert viser.backend.port == 9000
    assert gl.eye == (1.0, 2.0, 3.0) and gl.streaming_view and not gl.backend.enable_shadows
    assert cfg.default_visualizer_cfg is None
    assert vars(viser).keys().isdisjoint(vars(viser.backend))
    assert vars(gl).keys().isdisjoint(vars(gl.backend))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        validate_launch(cfg)
    assert cfg.visualizer_cfgs == [viser, gl]

    with pytest.warns(DeprecationWarning, match=r"NewtonVisualizerCfg is deprecated in Isaac Lab 3\.2"):
        visualizer = instantiate(NewtonVisualizerCfg(eye=gl.eye, enable_shadows=False))
    assert type(visualizer.cfg) is VisualizerCfg
    assert visualizer.cfg.eye == gl.eye and not visualizer.cfg.backend.enable_shadows
    visualizer.close()
