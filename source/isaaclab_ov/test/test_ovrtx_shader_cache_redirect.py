# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the OVRTX driver shader-cache redirect.

The redirect runs before renderer construction and its only observable effect is
which directory the driver writes to, so a broken redirect otherwise surfaces as
nothing louder than a slow test. These cover that boundary with a fake settings
applier: no GPU, no ovrtx runtime, no renderer.
"""

from pathlib import Path

import pytest
from isaaclab_ov.renderers import ovrtx_shader_cache
from isaaclab_ov.renderers.ovrtx_shader_cache import (
    SHADER_CACHE_PATH_ENV,
    apply_shader_cache_settings,
    redirect_shader_cache,
)

_CACHE_PATH = "/tmp/isaaclab-ovrtx-kitless-cache"

# Only ever forwarded to the patched applier factory, so its contents never matter.
_CONFIG = object()


class _RecordingApplier:
    """Settings applier that records what it was handed and can reject one setting."""

    def __init__(self, reject: str | None = None):
        self.applied: list[str] = []
        self._reject = reject

    def __call__(self, setting: str) -> bool:
        self.applied.append(setting)
        return self._reject is None or self._reject not in setting


@pytest.mark.parametrize("rejected", ["driverShaderCachePath", "driverAppShaderCachePath"])
def test_apply_settings_raises_when_a_setting_is_rejected(rejected, caplog):
    """A rejected setting must fail loudly, and must not be reported as a working redirect."""
    applier = _RecordingApplier(reject=rejected)

    with caplog.at_level("INFO", logger=ovrtx_shader_cache.__name__):
        with pytest.raises(RuntimeError, match=rejected):
            apply_shader_cache_settings(applier, _CACHE_PATH)

    assert "redirected" not in caplog.text


def test_redirect_is_skipped_when_env_var_is_unset(monkeypatch):
    """Without the env var the renderer must not touch settings at all."""
    monkeypatch.delenv(SHADER_CACHE_PATH_ENV, raising=False)
    monkeypatch.delenv("OVRTX_SHADER_CACHE_SEED", raising=False)
    monkeypatch.setattr(
        ovrtx_shader_cache,
        "acquire_settings_applier",
        lambda config: pytest.fail("settings must not be queried when the env var is unset"),
    )

    redirect_shader_cache(_CONFIG)


def test_redirect_applies_settings_with_the_renderer_config(monkeypatch):
    """The requested path must reach both settings, and the renderer's config the applier.

    The applier factory is what initializes the ovrtx library, and initialization
    runs once per process, so a config dropped here is a config the renderer never
    gets - losing its log sink and level with no other symptom.
    """
    applier = _RecordingApplier()
    seen = []
    monkeypatch.setenv(SHADER_CACHE_PATH_ENV, _CACHE_PATH)
    monkeypatch.setattr(
        ovrtx_shader_cache,
        "acquire_settings_applier",
        lambda config: seen.append(config) or applier,
    )

    redirect_shader_cache(_CONFIG)

    assert seen == [_CONFIG]
    assert applier.applied == [
        f"--/rtx/shaderDb/driverShaderCachePath={_CACHE_PATH}",
        f"--/rtx/shaderDb/driverAppShaderCachePath={_CACHE_PATH}",
    ]


def test_renderer_reuses_private_writes_without_modifying_shader_seed(tmp_path, monkeypatch):
    (tmp_path / "shaders").write_bytes(b"warm")
    monkeypatch.delenv(SHADER_CACHE_PATH_ENV, raising=False)
    monkeypatch.setenv("OVRTX_SHADER_CACHE_SEED", str(tmp_path))
    applier = _RecordingApplier()
    monkeypatch.setattr(ovrtx_shader_cache, "acquire_settings_applier", lambda config: applier)

    redirect_shader_cache(_CONFIG)
    shaders = Path(applier.applied[0].split("=", 1)[1]) / "shaders"
    assert shaders.read_bytes() == b"warm"
    shaders.write_bytes(b"updated")
    redirect_shader_cache(_CONFIG)
    assert applier.applied[:2] == applier.applied[2:]
    assert shaders.read_bytes() == b"updated"
    assert (tmp_path / "shaders").read_bytes() == b"warm"


def test_redirect_raises_when_settings_extension_is_unavailable(monkeypatch):
    """A runtime without the settings extension must fail loudly.

    Silently recompiling at the default cache path would leave CI reporting the
    restore as a hit even though nothing was redirected.
    """
    monkeypatch.setenv(SHADER_CACHE_PATH_ENV, _CACHE_PATH)
    monkeypatch.setattr(ovrtx_shader_cache, "acquire_settings_applier", lambda config: None)

    with pytest.raises(RuntimeError, match=SHADER_CACHE_PATH_ENV):
        redirect_shader_cache(_CONFIG)
