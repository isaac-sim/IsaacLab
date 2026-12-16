# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# pyright: reportPrivateUsage=none

"""Tests for CloudXR runtime auto-launch lifecycle.

These tests exercise the CloudXR auto-launch logic in
:class:`~isaaclab_teleop.session_lifecycle.TeleopSessionLifecycle` without
requiring the Omniverse/Isaac Sim stack or a real CloudXR installation.

All heavy dependencies (isaacteleop, carb, omni.kit, isaacsim) are
stubbed out via ``sys.modules`` and ``unittest.mock`` so these tests run
in a plain Python environment.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

# Every test here runs on stubs, without Isaac Sim.
pytestmark = pytest.mark.kitless

# ---------------------------------------------------------------------------
# Stub out isaacteleop and Kit modules before any isaaclab_teleop imports.
# TeleopSessionLifecycle.__init__ tries to import several Kit/XR modules;
# we inject stubs so the constructor can complete without Omniverse.
# ---------------------------------------------------------------------------

_MODULES_TO_STUB = [
    "isaacteleop",
    "isaacteleop.cloudxr",
    "isaacteleop.cloudxr.runtime",
    "isaacteleop.oxr",
    "isaacteleop.retargeting_engine",
    "isaacteleop.retargeting_engine.interface",
    "isaacteleop.retargeting_engine.interface.execution_events",
    "isaacteleop.retargeting_engine.interface.retargeter_core_types",
    "isaacteleop.retargeting_engine.interface.tensor_group_type",
    "isaacteleop.retargeting_engine.deviceio_source_nodes",
    "isaacteleop.retargeting_engine.deviceio_source_nodes.deviceio_tensor_types",
    "isaacteleop.retargeting_engine_ui",
    "isaacteleop.teleop_session_manager",
    "isaacteleop.teleop_session_manager.teleop_state_manager_retargeter",
    "isaacteleop.teleop_session_manager.teleop_state_manager_types",
    "isaacsim",
    "isaacsim.kit",
    "isaacsim.kit.xr",
    "isaacsim.kit.xr.teleop",
    "isaacsim.kit.xr.teleop.bridge",
    "carb",
    "carb.settings",
    "carb.eventdispatcher",
    "omni",
    "omni.kit",
    "omni.kit.app",
    "omni.kit.xr",
    "omni.kit.xr.system",
    "omni.kit.xr.system.openxr",
]

_stubs_installed: dict[str, ModuleType | MagicMock] = {}


def _install_stubs():
    """Insert MagicMock modules for all heavy dependencies."""
    for name in _MODULES_TO_STUB:
        if name not in sys.modules:
            sys.modules[name] = _stubs_installed.setdefault(name, MagicMock())
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            setattr(sys.modules[parent_name], child_name, sys.modules[name])

    @dataclass
    class DeadlinePacingConfig:
        safety_margin_s: float = 0.025

    @dataclass
    class RetargetingExecutionConfig:
        mode: str = "sync"
        pacing: DeadlinePacingConfig | None = None

    tsm = sys.modules["isaacteleop.teleop_session_manager"]
    tsm.DeadlinePacingConfig = DeadlinePacingConfig  # type: ignore[attr-defined]
    tsm.RetargetingExecutionConfig = RetargetingExecutionConfig  # type: ignore[attr-defined]


def _restore_stubs():
    """Remove stubs installed for this test module from ``sys.modules``."""
    for name in reversed(_MODULES_TO_STUB):
        stub = _stubs_installed.get(name)
        if stub is None:
            continue
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            parent = sys.modules.get(parent_name)
            if parent is not None and getattr(parent, child_name, None) is stub:
                delattr(parent, child_name)
        if sys.modules.get(name) is stub:
            del sys.modules[name]


_install_stubs()

from isaaclab_teleop.isaac_teleop_cfg import (  # noqa: E402
    CLOUDXR_AVP_ENV,
    CLOUDXR_JS_ENV,
    CLOUDXR_STANDALONE_ENV,
    IsaacTeleopCfg,
)
from isaaclab_teleop.session_lifecycle import TeleopSessionLifecycle, cloudxr_eula_accepted  # noqa: E402

_restore_stubs()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _stub_heavy_dependencies():
    """Keep CloudXR tests isolated from modules collected later in the suite."""
    _install_stubs()
    yield
    _restore_stubs()


def _make_cfg() -> IsaacTeleopCfg:
    """Build a minimal IsaacTeleopCfg with a dummy pipeline_builder."""
    return IsaacTeleopCfg(
        pipeline_builder=lambda: MagicMock(),
        control_channel_uuid=None,
    )


def _make_lifecycle(
    cloudxr_env_file: str | None = None,
    auto_launch_cloudxr: bool = True,
) -> TeleopSessionLifecycle:
    """Create a TeleopSessionLifecycle with Kit dependencies safely stubbed."""
    cfg = _make_cfg()
    return TeleopSessionLifecycle(
        cfg,
        cloudxr_env_file=cloudxr_env_file,
        auto_launch_cloudxr=auto_launch_cloudxr,
    )


@pytest.mark.parametrize("entry", ["lifecycle", "device", "factory"])
def test_positional_recording_options_preserve_public_constructor_contract(entry):
    """Existing positional MCAP/debug/haptic arguments must not become XR handles.

    Exercise all three public argument-binding boundaries without opening an XR
    session. Native recording/playback correctness has a separate owner.
    """
    from isaaclab_teleop.isaac_teleop_device import IsaacTeleopDevice, create_isaac_teleop_device

    cfg = _make_cfg()
    if entry == "lifecycle":
        lifecycle = TeleopSessionLifecycle(cfg, None, False, False, "capture.mcap", None, True, None)
    elif entry == "device":
        device = IsaacTeleopDevice(cfg, None, False, False, "capture.mcap", None, True, None)
        lifecycle = device._session_lifecycle
    else:
        device = create_isaac_teleop_device(cfg, "cpu", None, None, False, False, "capture.mcap", None, True, None)
        lifecycle = device._session_lifecycle
    assert lifecycle._mcap_record_path == "capture.mcap"
    assert lifecycle._mcap_replay_path is None
    assert lifecycle._enable_debug_visualization is True
    assert lifecycle._external_oxr_handles_provider is None


# ============================================================================
# Shipped .env profile paths
# ============================================================================


class TestEnvProfilePaths:
    """Tests for the shipped .env profile path constants."""

    @pytest.mark.parametrize(
        ("env_file", "expected_name"),
        [
            (CLOUDXR_AVP_ENV, "avp-cloudxr.env"),
            (CLOUDXR_JS_ENV, "cloudxrjs-cloudxr.env"),
            (CLOUDXR_STANDALONE_ENV, "cloudxr-standalone.env"),
        ],
    )
    def test_env_file_exists(self, env_file, expected_name):
        assert Path(env_file).is_file(), f"Missing: {env_file}"
        assert Path(env_file).name == expected_name


# ============================================================================
# Isaac Capture execution config
# ============================================================================


class TestRetargetingExecutionConfig:
    """Tests for Isaac Lab's Isaac Capture retargeting execution defaults."""

    def test_session_config_receives_deadline_paced_pipelined_retargeting(self):
        """An unset retargeting execution config resolves to the pipelined default at session start."""
        cfg = _make_cfg()

        # The default is deferred (``None``) so that constructing the config never
        # requires the optional ``isaacteleop`` package.
        assert cfg.retargeting_execution is None

        lifecycle = TeleopSessionLifecycle(cfg)
        lifecycle._pipeline = MagicMock()
        lifecycle._teleop_control_pipeline = None

        session_config_cls = MagicMock(return_value=MagicMock())
        session_cls = MagicMock()
        fake_tsm_module = sys.modules["isaacteleop.teleop_session_manager"]

        with (
            patch.object(fake_tsm_module, "TeleopSessionConfig", session_config_cls),
            patch.object(fake_tsm_module, "TeleopSession", session_cls),
            patch.object(lifecycle, "_ensure_xr_ar_profile_enabled"),
            patch.object(lifecycle, "_acquire_kit_oxr_handles", return_value=object()),
        ):
            assert lifecycle.try_start_session() is True

        resolved_execution = session_config_cls.call_args.kwargs["retargeting_execution"]
        assert resolved_execution.mode == "pipelined"
        assert resolved_execution.pacing.safety_margin_s == 0.025

    @pytest.mark.parametrize(
        ("replay", "kit", "expected"),
        [(True, False, "sync"), (True, True, "pipelined"), (False, False, "pipelined")],
    )
    def test_only_a_kitless_replay_retargets_synchronously(self, monkeypatch, replay, kit, expected):
        """A kitless MCAP replay consumes one recorded frame per step; live sessions and Kit keep the default."""
        from isaaclab_teleop import session_lifecycle

        monkeypatch.setattr(session_lifecycle, "has_kit", lambda: kit)
        lifecycle = TeleopSessionLifecycle(_make_cfg(), mcap_replay_path="recording.mcap" if replay else None)
        assert lifecycle._resolved_retargeting_execution().mode == expected

    def test_a_task_execution_mode_overrides_the_kitless_replay_default(self, monkeypatch):
        """An execution mode set by the task is used as given."""
        from isaaclab_teleop import session_lifecycle

        monkeypatch.setattr(session_lifecycle, "has_kit", lambda: False)
        cfg = _make_cfg()
        cfg.retargeting_execution = sys.modules["isaacteleop.teleop_session_manager"].RetargetingExecutionConfig(
            mode="pipelined"
        )
        lifecycle = TeleopSessionLifecycle(cfg, mcap_replay_path="recording.mcap")
        assert lifecycle._resolved_retargeting_execution() is cfg.retargeting_execution


class TestExternalOpenXRHandles:
    """Tests for borrowing OVXR-owned OpenXR handles without the Kit bridge."""

    def test_provider_handles_are_passed_to_teleop_session(self):
        handles = object()
        lifecycle = TeleopSessionLifecycle(
            _make_cfg(),
            use_kit_xr_bridge=False,
            external_oxr_handles_provider=lambda: handles,
        )
        lifecycle._pipeline = MagicMock()
        lifecycle._teleop_control_pipeline = None
        session_config_cls = MagicMock(return_value=MagicMock())
        session_cls = MagicMock()
        fake_tsm_module = sys.modules["isaacteleop.teleop_session_manager"]

        with (
            patch.object(fake_tsm_module, "TeleopSessionConfig", session_config_cls),
            patch.object(fake_tsm_module, "TeleopSession", session_cls),
        ):
            assert lifecycle.try_start_session() is True

        assert session_config_cls.call_args.kwargs["oxr_handles"] is handles

    def test_provider_none_defers_session_creation(self):
        lifecycle = TeleopSessionLifecycle(
            _make_cfg(),
            use_kit_xr_bridge=False,
            external_oxr_handles_provider=lambda: None,
        )
        lifecycle._pipeline = MagicMock()
        lifecycle._teleop_control_pipeline = None

        assert lifecycle.try_start_session() is False
        assert lifecycle.is_active is False


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("rollback_fails", [False, True])
@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_failed_session_entry_is_not_published_as_active(tmp_path, monkeypatch, replay, rollback_fails, error_type):
    recording = tmp_path / "recording.mcap"
    recording.touch()
    replay_module = ModuleType("isaacteleop.deviceio_session")
    replay_module.McapReplayConfig = MagicMock()
    monkeypatch.setitem(sys.modules, replay_module.__name__, replay_module)
    lifecycle = TeleopSessionLifecycle(
        _make_cfg(),
        use_kit_xr_bridge=False,
        mcap_replay_path=str(recording) if replay else None,
    )
    lifecycle._pipeline = MagicMock()
    startup_error = error_type("session entry failed")
    session_cls = MagicMock()
    session_cls.return_value.cleanup_failed = rollback_fails
    session_cls.return_value.__enter__.side_effect = startup_error
    fake_tsm_module = sys.modules["isaacteleop.teleop_session_manager"]
    with patch.object(fake_tsm_module, "TeleopSession", session_cls):
        with pytest.raises(error_type) as caught:
            lifecycle.try_start_session()
        assert caught.value is startup_error
        assert not lifecycle.is_active
        if rollback_fails:
            assert lifecycle._session is session_cls.return_value
            assert lifecycle.session_cleanup_failed
            for operation in (lifecycle.try_start_session, lifecycle.step, lifecycle.stop):
                with pytest.raises(error_type) as repeated:
                    operation()
                assert repeated.value is startup_error
            assert session_cls.call_count == 1
            session_cls.return_value.__exit__.assert_not_called()
        else:
            assert lifecycle._session is None
            session_cls.return_value.__enter__.side_effect = None
            assert lifecycle.try_start_session()
            assert session_cls.call_count == 2
            assert lifecycle._session is session_cls.return_value


def test_device_failed_entry_stops_partial_session():
    """Python does not call __exit__ when __enter__ fails after runtime launch."""
    from isaaclab_teleop.isaac_teleop_device import IsaacTeleopDevice

    startup_error = RuntimeError("pipeline construction failed")
    cfg = _make_cfg()
    cfg.pipeline_builder = MagicMock(side_effect=startup_error)
    device = IsaacTeleopDevice(cfg, cloudxr_env_file="test.env", use_kit_xr_bridge=False)
    launcher_class = MagicMock()
    launcher = launcher_class.return_value
    with (
        patch.object(device._session_lifecycle, "_run_system_check"),
        patch.object(sys.modules["isaacteleop.cloudxr"], "CloudXRLauncher", launcher_class),
        patch.dict(os.environ, {"ISAACLAB_CXR_SKIP_AUTOLAUNCH": "0"}),
        pytest.raises(RuntimeError) as caught,
    ):
        with device:
            pytest.fail("entry must fail")
    assert caught.value is startup_error
    launcher.stop.assert_called_once()
    assert device._session_lifecycle._cloudxr_launcher is None


@pytest.mark.parametrize("body_error", [False, True])
def test_device_anchor_cleanup_does_not_skip_session_stop(body_error):
    from isaaclab_teleop.isaac_teleop_device import IsaacTeleopDevice

    device = IsaacTeleopDevice(_make_cfg(), use_kit_xr_bridge=False)
    cleanup_error = RuntimeError("anchor subscription cleanup failed")
    primary = ValueError("body failed") if body_error else None
    device._anchor_manager.cleanup = MagicMock(side_effect=cleanup_error)
    device._session_lifecycle.stop = MagicMock()
    try:
        if primary is None:
            with pytest.raises(RuntimeError) as caught:
                device.__exit__(None, None, None)
            assert caught.value is cleanup_error
        else:
            assert device.__exit__(type(primary), primary, None) is False
            assert any("anchor subscription" in note for note in primary.__notes__)
        device._session_lifecycle.stop.assert_called_once()
    finally:
        device._anchor_manager.cleanup = MagicMock()


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
def test_ui_cleanup_failure_still_drains_session_and_runtime(error_type):
    lifecycle = _make_lifecycle()
    cleanup_error = error_type("UI cleanup failed")
    lifecycle._retargeting_ui_ctx = MagicMock()
    lifecycle._retargeting_ui_ctx.__exit__.side_effect = cleanup_error
    session, launcher = MagicMock(), MagicMock()
    lifecycle._session, lifecycle._cloudxr_launcher = session, launcher
    with pytest.raises(error_type) as caught:
        lifecycle.stop()
    assert caught.value is cleanup_error
    session.__exit__.assert_called_once()
    launcher.stop.assert_called_once()
    assert lifecycle._session is None
    assert lifecycle._cloudxr_launcher is None


@pytest.mark.parametrize("replay", [False, True])
def test_session_cleanup_error_without_borrowed_handles_is_suppressed(replay):
    """Kit "Stop AR" invalidates the handles, so a failed exit still releases the session and runtime."""
    lifecycle = TeleopSessionLifecycle(_make_cfg(), mcap_replay_path="recording.mcap" if replay else None)
    session, launcher = MagicMock(), MagicMock()
    session.__exit__.side_effect = RuntimeError("XR_ERROR_HANDLE_INVALID")
    lifecycle._session, lifecycle._cloudxr_launcher = session, launcher
    lifecycle.stop()
    session.__exit__.assert_called_once()
    assert lifecycle._session is None
    assert not lifecycle.session_cleanup_failed
    launcher.stop.assert_called_once()


@pytest.mark.parametrize(
    "body_error,error_type,replay",
    [
        (False, RuntimeError, False),
        (True, RuntimeError, False),
        (False, KeyboardInterrupt, False),
        (True, KeyboardInterrupt, False),
        (False, ValueError, True),
        (True, RuntimeError, True),
    ],
)
def test_session_exit_failure_is_visible_and_retains_resources(body_error, error_type, replay):
    """OVXR replay exit failures stay visible even though input borrows no OpenXR handles."""
    lifecycle = TeleopSessionLifecycle(
        _make_cfg(),
        use_kit_xr_bridge=False,
        external_oxr_handles_provider=None if replay else lambda: object(),
        ovxr_session=replay,
        mcap_replay_path="recording.mcap" if replay else None,
    )
    session, launcher = MagicMock(), MagicMock()
    cleanup_error = error_type("native drain failed")
    primary = ValueError("body failed") if body_error else None
    session.__exit__.side_effect = cleanup_error
    lifecycle._session, lifecycle._cloudxr_launcher = session, launcher
    if primary is None:
        with pytest.raises(error_type) as caught:
            lifecycle.stop()
        assert caught.value is cleanup_error
    else:
        try:
            lifecycle.stop(type(primary), primary, None)
        except BaseException as error:
            pytest.fail(f"Cleanup replaced the original body failure with {error!r}")
        assert any("native drain failed" in note for note in primary.__notes__)
    assert lifecycle._session is session
    assert lifecycle.session_cleanup_failed
    assert lifecycle._cloudxr_launcher is launcher
    launcher.stop.assert_not_called()


# ============================================================================
# _ensure_cloudxr_runtime
# ============================================================================


class TestEnsureCloudXRRuntime:
    """Tests for the ``_ensure_cloudxr_runtime`` method on TeleopSessionLifecycle."""

    @pytest.mark.parametrize("value", ["1", " 1 "])
    def test_skip_when_env_var_set(self, value):
        """ISAACLAB_CXR_SKIP_AUTOLAUNCH=1 skips the launch, even with auto-launch enabled; whitespace is stripped."""
        lifecycle = _make_lifecycle(cloudxr_env_file="/tmp/test.env")

        with patch.dict(os.environ, {"ISAACLAB_CXR_SKIP_AUTOLAUNCH": value}):
            lifecycle._ensure_cloudxr_runtime()

        assert lifecycle._cloudxr_launcher is None

    def test_no_skip_when_env_var_zero(self):
        """ISAACLAB_CXR_SKIP_AUTOLAUNCH=0 does NOT skip the launch."""
        mock_cls = MagicMock()
        fake_module = MagicMock()
        fake_module.CloudXRLauncher = mock_cls

        lifecycle = _make_lifecycle(cloudxr_env_file="/tmp/test.env")

        with (
            patch.dict(os.environ, {"ISAACLAB_CXR_SKIP_AUTOLAUNCH": "0"}),
            patch.dict(sys.modules, {"isaacteleop.cloudxr": fake_module}),
        ):
            lifecycle._ensure_cloudxr_runtime()

        assert lifecycle._cloudxr_launcher is not None

    def test_idempotency(self):
        """Calling _ensure_cloudxr_runtime twice does not create a second launcher."""
        sentinel = MagicMock()
        lifecycle = _make_lifecycle(cloudxr_env_file="/tmp/test.env")
        lifecycle._cloudxr_launcher = sentinel

        lifecycle._ensure_cloudxr_runtime()

        assert lifecycle._cloudxr_launcher is sentinel

    @pytest.mark.parametrize("runtime_live", [False, True])
    def test_launcher_owns_the_runtime_it_starts(self, runtime_live):
        """The launcher owns a runtime it starts and only attaches to one that is already serving.

        ``stop()`` ends an owned runtime. The launcher's default instead starts a detached service,
        which outlives the script and makes the next OVXR session fail to start.
        """
        mock_cls = MagicMock()
        lifecycle = _make_lifecycle(cloudxr_env_file="/etc/cxr.env")

        fake_module = MagicMock()
        fake_module.CloudXRLauncher = mock_cls
        is_runtime_live = MagicMock(return_value=runtime_live)

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.dict(sys.modules, {"isaacteleop.cloudxr": fake_module}),
            patch.object(sys.modules["isaacteleop.cloudxr.runtime"], "is_runtime_live", is_runtime_live),
        ):
            os.environ.pop("ISAACLAB_CXR_SKIP_AUTOLAUNCH", None)
            os.environ.pop("ISAACLAB_CXR_ACCEPT_EULA", None)
            lifecycle._ensure_cloudxr_runtime()

        is_runtime_live.assert_called_once_with(str(Path.home() / ".cloudxr" / "run"))
        mock_cls.assert_called_once_with(
            install_dir=str(Path.home() / ".cloudxr"),
            env_config="/etc/cxr.env",
            accept_eula=False,
            run_embedded=not runtime_live,
        )
        assert lifecycle._cloudxr_launcher is mock_cls.return_value


# ============================================================================
# CloudXR EULA acceptance
# ============================================================================


class TestCloudXREulaAcceptance:
    """Tests for the ``ISAACLAB_CXR_ACCEPT_EULA`` opt-in."""

    @staticmethod
    def _accept_eula_passed_to_launcher() -> bool:
        """Run ``_ensure_cloudxr_runtime`` and return the ``accept_eula`` it passed."""
        mock_cls = MagicMock()
        fake_module = MagicMock()
        fake_module.CloudXRLauncher = mock_cls
        lifecycle = _make_lifecycle(cloudxr_env_file="/etc/cxr.env")

        with patch.dict(sys.modules, {"isaacteleop.cloudxr": fake_module}):
            lifecycle._ensure_cloudxr_runtime()

        return mock_cls.call_args.kwargs["accept_eula"]

    @pytest.mark.parametrize("value", ["1", " 1 ", "\t1\n", "y", "Y", "yes", "Yes", "YES"])
    def test_accepts_affirmative_values(self, value):
        """``y``/``yes``/``1`` accept the license, case- and whitespace-insensitively.

        These are the spellings ``OMNI_KIT_ACCEPT_EULA`` takes, so a user who accepts the
        Omniverse license the documented way can spell the CloudXR one the same.
        """
        with patch.dict(os.environ, {"ISAACLAB_CXR_ACCEPT_EULA": value}):
            os.environ.pop("ISAACLAB_CXR_SKIP_AUTOLAUNCH", None)
            assert cloudxr_eula_accepted() is True
            assert self._accept_eula_passed_to_launcher() is True

    @pytest.mark.parametrize("value", ["0", "n", "no", "true", "", "11", "1 1"])
    def test_does_not_accept_for_other_values(self, value):
        """Anything not affirmative leaves the interactive prompt in place."""
        with patch.dict(os.environ, {"ISAACLAB_CXR_ACCEPT_EULA": value}):
            os.environ.pop("ISAACLAB_CXR_SKIP_AUTOLAUNCH", None)
            assert cloudxr_eula_accepted() is False
            assert self._accept_eula_passed_to_launcher() is False

    def test_does_not_accept_when_unset(self):
        """Unset keeps the pre-existing behaviour."""
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ISAACLAB_CXR_ACCEPT_EULA", None)
            os.environ.pop("ISAACLAB_CXR_SKIP_AUTOLAUNCH", None)
            assert cloudxr_eula_accepted() is False
            assert self._accept_eula_passed_to_launcher() is False

    def test_exported_from_package_root(self):
        """``teleop_replay_agent.py`` imports the helper from the package root, not the submodule."""
        import isaaclab_teleop

        assert isaaclab_teleop.cloudxr_eula_accepted is cloudxr_eula_accepted


# ============================================================================
# Lifecycle start/stop integration with CloudXR
# ============================================================================


class TestLifecycleCloudXRIntegration:
    """Tests for CloudXR launch/shutdown within the start()/stop() lifecycle."""

    def _make_started_lifecycle(self) -> tuple[TeleopSessionLifecycle, MagicMock]:
        """Build a lifecycle whose start() has been called with a mock launcher."""
        mock_cls = MagicMock()
        lifecycle = _make_lifecycle(cloudxr_env_file="/tmp/test.env")

        fake_cxr_module = MagicMock()
        fake_cxr_module.CloudXRLauncher = mock_cls

        fake_teleop_modules = {
            "isaacteleop.cloudxr": fake_cxr_module,
            "isaacteleop.retargeting_engine.deviceio_source_nodes": MagicMock(),
            "isaacteleop.retargeting_engine.interface": MagicMock(),
        }

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.dict(sys.modules, fake_teleop_modules),
        ):
            os.environ.pop("ISAACLAB_CXR_SKIP_AUTOLAUNCH", None)
            lifecycle.start()

        return lifecycle, mock_cls.return_value

    def test_start_launches_runtime(self):
        """start() invokes _ensure_cloudxr_runtime when cloudxr_env_file is set."""
        lifecycle, mock_launcher = self._make_started_lifecycle()
        assert lifecycle._cloudxr_launcher is mock_launcher

    def test_stop_calls_launcher_stop(self):
        """stop() calls CloudXRLauncher.stop()."""
        lifecycle, mock_launcher = self._make_started_lifecycle()
        lifecycle.stop()
        mock_launcher.stop.assert_called_once()
        # After a successful stop(), the launcher reference is cleared.
        assert lifecycle._cloudxr_launcher is None

    def test_stop_retains_launcher_on_runtime_error(self):
        """When CloudXRLauncher.stop() raises RuntimeError, the launcher is retained for atexit."""
        lifecycle, mock_launcher = self._make_started_lifecycle()
        mock_launcher.stop.side_effect = RuntimeError("process not found")

        lifecycle.stop()

        assert lifecycle._cloudxr_launcher is mock_launcher

    def test_start_without_cloudxr_env_file(self):
        """start() and stop() work normally when no cloudxr_env_file is provided."""
        lifecycle = _make_lifecycle(cloudxr_env_file=None)

        fake_teleop_modules = {
            "isaacteleop.retargeting_engine.deviceio_source_nodes": MagicMock(),
            "isaacteleop.retargeting_engine.interface": MagicMock(),
        }

        with patch.dict(sys.modules, fake_teleop_modules):
            lifecycle.start()

        assert lifecycle._cloudxr_launcher is None

        lifecycle.stop()
        assert lifecycle._cloudxr_launcher is None

    def test_start_with_auto_launch_disabled(self):
        """start() skips CloudXR launch when auto_launch_cloudxr=False."""
        lifecycle = _make_lifecycle(
            cloudxr_env_file="/tmp/test.env",
            auto_launch_cloudxr=False,
        )

        fake_teleop_modules = {
            "isaacteleop.retargeting_engine.deviceio_source_nodes": MagicMock(),
            "isaacteleop.retargeting_engine.interface": MagicMock(),
        }

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.dict(sys.modules, fake_teleop_modules),
        ):
            os.environ.pop("ISAACLAB_CXR_SKIP_AUTOLAUNCH", None)
            lifecycle.start()

        assert lifecycle._cloudxr_launcher is None

    @pytest.mark.parametrize(("preset", "expected"), [(None, "true"), ("false", "false")])
    def test_start_silences_openxr_runtime_errors_unless_overridden(self, preset, expected):
        """start() defaults OXR_NO_PRINTING to true and keeps a value the user already set."""
        lifecycle = _make_lifecycle(cloudxr_env_file=None)

        fake_teleop_modules = {
            "isaacteleop.retargeting_engine.deviceio_source_nodes": MagicMock(),
            "isaacteleop.retargeting_engine.interface": MagicMock(),
        }

        with (
            patch.dict(os.environ, {}, clear=False),
            patch.dict(sys.modules, fake_teleop_modules),
        ):
            os.environ.pop("OXR_NO_PRINTING", None)
            if preset is not None:
                os.environ["OXR_NO_PRINTING"] = preset
            lifecycle.start()
            assert os.environ["OXR_NO_PRINTING"] == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
