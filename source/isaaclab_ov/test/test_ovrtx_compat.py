# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check OV startup and route diagnostics before native allocation."""

import sys
from importlib import metadata
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from isaaclab_ov import ovstage_compat
from isaaclab_ov.renderers import OVRTXRendererCfg, ovrtx_compat
from packaging.version import Version

from isaaclab.app import launch_simulation

pytestmark = pytest.mark.ov


@pytest.mark.parametrize(
    ("rtx_version", "stage_version", "usd_version", "error", "message"),
    [
        ("1.0.0.dev123", "0.4.0.1794520352", None, RuntimeError, r"requires ovstage 1\.0"),
        ("1.0.0.dev123", "1.0.0.dev123", None, ModuleNotFoundError, "ovstage_usd"),
        ("1.0.0.dev123", "1.0.0.dev123", "1.0.0.dev124", RuntimeError, r"requires ovstage==1\.0\.0\.dev124"),
        ("0.7.0.1794596436", "1.0.0.dev123", None, RuntimeError, r"ovrtx .* is incompatible with ovstage"),
        ("0.7.0.1794596436", "0.4.0.1794520352", "1.0.0.dev123", None, None),
    ],
)
def test_launcher_validates_wheel_pairing(
    monkeypatch: pytest.MonkeyPatch,
    rtx_version: str,
    stage_version: str,
    usd_version: str | None,
    error: type[Exception] | None,
    message: str | None,
) -> None:
    versions = {
        "ovrtx": rtx_version,
        "ovstage": stage_version,
        "ovstage-usd": usd_version,
        "ovfoundation": "1.0.0rc1",
    }
    requirements = {
        "ovrtx": ["ovfoundation==1.0.0rc1"],
        "ovstage": ["ovfoundation==1.0.0rc1"],
        "ovstage-usd": [f"ovstage=={usd_version}"],
    }

    def fake_distribution_version(package: str) -> str:
        version = versions[package]
        if version is None:
            raise metadata.PackageNotFoundError(package)
        return version

    register_schemas = Mock()
    wheel_metadata = SimpleNamespace(
        version=fake_distribution_version,
        requires=requirements.__getitem__,
        PackageNotFoundError=metadata.PackageNotFoundError,
    )
    monkeypatch.setattr(ovstage_compat, "metadata", wheel_metadata)
    monkeypatch.setattr(ovrtx_compat, "OVRTX_VERSION", Version(rtx_version))
    monkeypatch.setitem(sys.modules, "ovrtx", SimpleNamespace(register_schema_paths=register_schemas))
    monkeypatch.setitem(sys.modules, "ovstage_usd", None)
    # Each row stands for a new process with different installed wheel metadata.
    ovstage_compat.usd_population.cache_clear()
    ovrtx_compat.validate_ovrtx_installation.cache_clear()
    try:
        if error is None:
            with launch_simulation(OVRTXRendererCfg()):
                register_schemas.assert_called_once_with()
        else:
            with (
                pytest.raises(error, match=message),
                launch_simulation(OVRTXRendererCfg()),
            ):
                pytest.fail("Invalid installation reached user code")
            register_schemas.assert_not_called()
    finally:
        ovstage_compat.usd_population.cache_clear()
        ovrtx_compat.validate_ovrtx_installation.cache_clear()


def test_direct_backend_rejects_renderer_owned_scene_on_ovrtx_1_0(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a renderer-owned scene before configuring native OVRTX."""
    from isaaclab_ov.renderers import ovrtx_renderer

    monkeypatch.setattr(ovrtx_compat, "OVRTX_VERSION", Version("1.0.0.dev123"))
    renderer_config = Mock()
    monkeypatch.setattr(ovrtx_renderer, "RendererConfig", renderer_config)
    cfg = ovrtx_renderer.OVRTXBackendCfg(use_ovstage=False, read_gpu_transforms=False, device="cpu")

    with pytest.raises(ValueError, match="requires an independent OVStage"):
        ovrtx_renderer.OVRTXBackend(cfg)
    renderer_config.assert_not_called()
