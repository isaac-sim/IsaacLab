# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""App-free checks that the high-fidelity RTX defaults live only in the *.rendering.kit and stay in sync."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_APPS_DIR = Path(__file__).resolve().parents[4] / "apps"

# Kit loaded when cameras are enabled.
_RENDERING_KIT = (
    "isaaclab.python.rendering.kit",
    "isaaclab.python.headless.rendering.kit",
)

# Kit loaded when cameras are disabled.
_BASE_KIT = "isaaclab.python.kit"

# Defaults exclusive to the *.rendering.kit; keys also present in the *.kit are excluded so the
# negative test stays meaningful.
_HIGH_FIDELITY_DEFAULTS = (
    "rtx.rtpt.maxBounces",
    "rtx.shadows.enabled",
    "rtx.ambientOcclusion.enabled",
    "rtx.raytracing.cached.enabled",
    "rtx.viewTile.limit",
)

# Values both rendering kits must assign, as written in the kit files. Pinning the values (not only kit-to-kit
# agreement) catches a quality default changed or deleted in both kits at once.
_EXPECTED_RTX_DEFAULTS = {
    "rtx.translucency.enabled": "true",
    "rtx.reflections.enabled": "true",
    "rtx.indirectDiffuse.enabled": "true",
    "rtx-transient.dlssg.enabled": "false",
    "rtx.directLighting.sampledLighting.enabled": "true",
    "rtx.directLighting.sampledLighting.samplesPerPixel": "1",
    "rtx.sceneDb.ambientLightIntensity": "1.0",
    "rtx.shadows.enabled": "true",
    "rtx.rtpt.maxBounces": "3",
    "rtx.rtpt.cached.enabled": "false",
    "rtx.rtpt.lightcache.cached.enabled": "false",
    "rtx.rtpt.translucency.virtualMotion.enabled": "false",
    "rtx.rtpt.splitRoughReflection": "true",
    "rtx.rtpt.adaptiveSampling.disocclusion.enabled": "true",
    "rtx.rtpt.adaptiveSampling.disocclusion.spp": "4",
    "rtx.pathtracing.maxSamplesPerLaunch": "1000000",
    "rtx.viewTile.limit": "1000000",
    "rtx.raytracing.cached.enabled": "true",
    "rtx.raytracing.subpixel.mode": "1",
    "rtx.ambientOcclusion.enabled": "true",
    "rtx.ambientOcclusion.denoiserMode": "0",
    "rtx.post.dlss.execMode": "2",
}


def _read_kit(name: str) -> str:
    """Return the text of kit ``name`` under ``apps/``."""
    return (_APPS_DIR / name).read_text()


def _kit_defines(content: str, key: str) -> bool:
    """Return whether ``content`` assigns ``key``."""
    return re.search(rf"^\s*{re.escape(key)}\s*=", content, re.MULTILINE) is not None


def _kit_value(content: str, key: str) -> str | None:
    """Return the value assigned to ``key`` (comment stripped), or ``None`` if unset."""
    match = re.search(rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$", content, re.MULTILINE)
    if match is None:
        return None
    return match.group(1).split("#", 1)[0].strip()


def test_base_kit_omits_high_fidelity_defaults():
    """Base kit (cameras disabled) omits the high-fidelity RTX defaults."""
    content = _read_kit(_BASE_KIT)
    present = [key for key in _HIGH_FIDELITY_DEFAULTS if _kit_defines(content, key)]
    assert not present, f"{_BASE_KIT} unexpectedly defines high-fidelity RTX defaults: {present}"


@pytest.mark.pr
@pytest.mark.parametrize("kit", _RENDERING_KIT)
def test_rendering_kits_pin_rtx_quality_defaults(kit):
    """Each rendering kit assigns every high-fidelity RTX default its expected value (so the two kits also agree)."""
    content = _read_kit(kit)
    actual = {key: _kit_value(content, key) for key in _EXPECTED_RTX_DEFAULTS}
    assert actual == _EXPECTED_RTX_DEFAULTS
