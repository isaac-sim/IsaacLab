# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Isaac RTX global render settings."""

from __future__ import annotations

import importlib
import sys
import types

import pytest
from isaaclab_isaacsim.renderers.isaac_rtx_renderer_cfg import (
    IsaacRtxRendererGlobalSettingsCfg,
)

pytestmark = [pytest.mark.integration, pytest.mark.rendering]


class _FakeSettings:
    """Small settings manager double used by the Isaac RTX settings helper."""

    def __init__(self):
        self.values = {}

    def get(self, name: str):
        return self.values.get(name)

    def set(self, name: str, value):
        self.values[name] = value


class _FakeReplicatorSettings:
    """Replicator settings double for anti-aliasing calls."""

    def __init__(self):
        self.antialiasing = None

    def set_render_rtx_realtime(self, antialiasing):
        self.antialiasing = antialiasing


def _install_omni_stubs(monkeypatch) -> _FakeReplicatorSettings:
    """Install the Omniverse modules imported by the Isaac RTX utility."""
    omni_mod = types.ModuleType("omni")
    omni_mod.__path__ = []
    usd_mod = types.ModuleType("omni.usd")
    replicator_mod = types.ModuleType("omni.replicator")
    core_mod = types.ModuleType("omni.replicator.core")

    rep_settings = _FakeReplicatorSettings()
    setattr(core_mod, "settings", rep_settings)
    setattr(omni_mod, "usd", usd_mod)
    setattr(omni_mod, "replicator", replicator_mod)
    setattr(replicator_mod, "core", core_mod)

    monkeypatch.setitem(sys.modules, "omni", omni_mod)
    monkeypatch.setitem(sys.modules, "omni.usd", usd_mod)
    monkeypatch.setitem(sys.modules, "omni.replicator", replicator_mod)
    monkeypatch.setitem(sys.modules, "omni.replicator.core", core_mod)
    return rep_settings


def _import_isaac_rtx_utils(monkeypatch):
    """Import Isaac RTX utilities after installing Kit/Replicator stubs."""
    _install_omni_stubs(monkeypatch)
    return importlib.import_module("isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils")


def test_isaac_rtx_global_settings(monkeypatch):
    """Test that Isaac RTX global settings are applied by the helper."""
    rep_settings = _install_omni_stubs(monkeypatch)
    utils = importlib.import_module("isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils")
    settings = _FakeSettings()
    monkeypatch.setattr(utils, "get_settings_manager", lambda: settings)
    # the stubs replace Replicator, so there is no Kit extension to enable
    monkeypatch.setattr(utils, "enable_extension", lambda _name: None)
    global_settings = IsaacRtxRendererGlobalSettingsCfg(
        enable_translucency=True,
        enable_reflections=True,
        enable_global_illumination=True,
        antialiasing_mode="DLAA",
        enable_dlssg=True,
        enable_dl_denoiser=True,
        dlss_mode=0,
        enable_direct_lighting=True,
        samples_per_pixel=4,
        enable_shadows=True,
        enable_ambient_occlusion=True,
        max_bounces=4,
        split_glass=True,
        split_clearcoat=True,
        split_rough_reflection=True,
        ambient_light_intensity=0.5,
        ambient_occlusion_denoiser_mode=0,
        subpixel_mode=1,
        enable_cached_raytracing=True,
        max_samples_per_launch=500000,
        view_tile_limit=500000,
        carb_settings={
            "rtx.raytracing.subpixel.mode": 2,
            "/rtx/custom/setting": True,
        },
    )

    utils.apply_isaac_rtx_global_settings(global_settings)

    assert settings.get("/rtx/translucency/enabled") is True
    assert settings.get("/rtx/reflections/enabled") is True
    assert settings.get("/rtx/indirectDiffuse/enabled") is True
    assert settings.get("/rtx-transient/dlssg/enabled") is True
    assert settings.get("/rtx-transient/dldenoiser/enabled") is True
    assert settings.get("/rtx/post/dlss/execMode") == 0
    assert settings.get("/rtx/directLighting/enabled") is True
    assert settings.get("/rtx/directLighting/sampledLighting/samplesPerPixel") == 4
    assert settings.get("/rtx/shadows/enabled") is True
    assert settings.get("/rtx/ambientOcclusion/enabled") is True
    assert settings.get("/rtx/rtpt/maxBounces") == 4
    assert settings.get("/rtx/rtpt/splitGlass") is True
    assert settings.get("/rtx/rtpt/splitClearcoat") is True
    assert settings.get("/rtx/rtpt/splitRoughReflection") is True
    assert settings.get("/rtx/sceneDb/ambientLightIntensity") == 0.5
    assert settings.get("/rtx/ambientOcclusion/denoiserMode") == 0
    assert settings.get("/rtx/raytracing/subpixel/mode") == 2
    assert settings.get("/rtx/raytracing/cached/enabled") is True
    assert settings.get("/rtx/pathtracing/maxSamplesPerLaunch") == 500000
    assert settings.get("/rtx/viewTile/limit") == 500000
    assert settings.get("/rtx/custom/setting") is True
    assert rep_settings.antialiasing == "DLAA"


def test_isaac_rtx_determinism_settings(monkeypatch):
    """Write RTPT reproducibility carb settings to the global or a provided settings manager."""
    utils = _import_isaac_rtx_utils(monkeypatch)
    settings = _FakeSettings()
    monkeypatch.setattr(utils, "get_settings_manager", lambda: settings)

    utils.apply_isaac_rtx_determinism_settings()

    assert settings.get("/rtx/rendermode") == "RealTimePathTracing"
    assert settings.get("/rtx/rtpt/cached/enabled") is False
    assert settings.get("/rtx/rtpt/lightcache/cached/enabled") is False

    # a provided settings manager is used instead of the global one
    def _fail():
        raise AssertionError("global settings manager should not be queried when one is provided")

    monkeypatch.setattr(utils, "get_settings_manager", _fail)
    settings = _FakeSettings()

    utils.apply_isaac_rtx_determinism_settings(settings)

    assert settings.get("/rtx/rendermode") == "RealTimePathTracing"
    assert settings.get("/rtx/rtpt/cached/enabled") is False
    assert settings.get("/rtx/rtpt/lightcache/cached/enabled") is False
