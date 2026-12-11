# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kitless tests for how :class:`KitLauncher` resolves arguments, environment variables, and Kit settings."""

import argparse
import logging
import signal
import sys
from types import SimpleNamespace

import isaaclab_isaacsim.app as app_module
import isaaclab_isaacsim.app.kit_launcher as kit_launcher_module
import pytest
from isaaclab_isaacsim.app.kit_launcher import KitLauncher, _sanitize_sys_argv_for_kit
from isaaclab_visualizers.kit import KitBackendCfg

import isaaclab.app.sim_launcher as sim_launcher
from isaaclab.app import SimulationLauncher, add_launcher_args
from isaaclab.physics import PhysicsCfg
from isaaclab.sensors import CameraCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.renderers import ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING
from isaaclab.visualizers import VisualizerCfg


def _launcher_after_output_resolution(**state) -> KitLauncher:
    """Return a bare launcher with the attributes the output resolvers set, all requesting no visual output."""
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._kit_visualizer = False
    launcher._render_viewport = False
    launcher._video_enabled = False
    launcher._livestream = 0
    launcher._xr = False
    for name, value in state.items():
        setattr(launcher, name, value)
    return launcher


def test_sanitize_sys_argv_removes_trailing_pytest_verbosity(monkeypatch):
    """Remove a pytest verbosity flag even when it is the final argument."""
    monkeypatch.setitem(sys.modules, "pytest", object())

    result = _sanitize_sys_argv_for_kit(["test_script.py", "--capture=no", "-vv"])

    assert result == ["test_script.py"]


def test_sanitize_sys_argv_preserves_user_verbosity_outside_pytest(monkeypatch):
    """Preserve application verbosity flags when pytest is not running."""
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    argv = ["script.py", "-v"]

    result = _sanitize_sys_argv_for_kit(argv)

    assert result is argv


def test_sanitize_sys_argv_removes_pytest_marker_pair(monkeypatch):
    """Remove a pytest marker option together with its expression."""
    monkeypatch.setitem(sys.modules, "pytest", object())

    result = _sanitize_sys_argv_for_kit(["test_script.py", "-m", "not isaacsim_ci", "--keep"])

    assert result == ["test_script.py", "--keep"]


def _resolve_devices_and_kit_args(launcher_args: dict, monkeypatch, *, xr: bool = False) -> tuple[dict, list[str]]:
    """Resolve device settings and Kit arguments without constructing an ``KitLauncher``.

    ``_resolve_kit_args`` extends ``sys.argv``, so the caller's argv is isolated.
    """
    monkeypatch.setattr(sys, "argv", ["script.py"])
    launcher = _launcher_after_output_resolution(_deferred_cuda_device_id=None, _xr=xr)
    KitLauncher._resolve_device_settings(launcher, launcher_args)
    KitLauncher._resolve_kit_args(launcher, launcher_args)
    return launcher_args, launcher._kit_args


@pytest.mark.parametrize(
    ("launcher_args", "expected_renderer_args"),
    [
        pytest.param(
            {"device": "cuda:1", "multi_gpu": False},
            ["--/renderer/multiGpu/activeCudaGpus=1,"],
            id="single-gpu",
        ),
        pytest.param(
            {"device": "cuda:1", "multi_gpu": False, "kit_args": "--/renderer/multiGpu/activeCudaGpus=3,"},
            ["--/renderer/multiGpu/activeCudaGpus=3,"],
            id="explicit-kit-arg",
        ),
        pytest.param({"device": "cuda:1"}, [], id="multi-gpu"),
        # ``launch_simulation`` resolved the per-rank device before the launcher runs
        pytest.param({"device": "cuda:1", "distributed": True}, ["--/renderer/multiGpu/activeCudaGpus=1,"], id="rank"),
    ],
)
def test_devices_selected_by_cuda_index(launcher_args, expected_renderer_args, monkeypatch):
    """Select physics and single-GPU rendering devices by CUDA index."""
    for name in ("PXR_WORK_THREAD_LIMIT", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "0")
    args, kit_args = _resolve_devices_and_kit_args(launcher_args, monkeypatch)

    renderer_args = [arg for arg in kit_args if arg.startswith("--/renderer/multiGpu/activeCudaGpus=")]
    assert renderer_args == expected_renderer_args
    assert args["physics_gpu"] == 1
    assert "active_gpu" not in args


@pytest.mark.parametrize(
    ("launcher_args", "expected_renderer_args", "expected_physics_gpu"),
    [
        pytest.param(
            {"device": "cuda:1", "device_explicit": True},
            ["--/renderer/multiGpu/activeCudaGpus=1,"],
            1,
            id="xr-explicit-cuda-device",
        ),
        pytest.param({}, [], 0, id="xr-default-cpu-device"),
    ],
)
def test_xr_pins_the_renderer_only_for_a_cuda_device(
    launcher_args, expected_renderer_args, expected_physics_gpu, monkeypatch
):
    """Pin the renderer under XR when a CUDA device is selected, and only then.

    XR streams one stereo swapchain that the CloudXR compositor imports, so the renderer and
    the compositor have to agree on a device. A bare ``--xr`` resolves to ``cpu``, where there
    is no simulation GPU to align to, so Kit keeps its own choice -- forcing CUDA 0 there would
    break hosts whose display is not attached to GPU 0.
    """
    args, kit_args = _resolve_devices_and_kit_args(launcher_args, monkeypatch, xr=True)

    renderer_args = [arg for arg in kit_args if arg.startswith("--/renderer/multiGpu/activeCudaGpus=")]
    assert renderer_args == expected_renderer_args
    assert args["physics_gpu"] == expected_physics_gpu


@pytest.mark.parametrize(
    ("launcher_state", "expected_enabled"),
    [
        pytest.param({}, False, id="headless-training"),
        pytest.param({"_kit_visualizer": True}, True, id="kit-visualizer"),
        pytest.param({"_render_viewport": True}, True, id="viewport"),
        pytest.param({"_video_enabled": True}, True, id="video"),
        pytest.param({"_livestream": 1}, True, id="livestream"),
        pytest.param({"_xr": True}, True, id="xr"),
    ],
)
def test_spectator_view_follows_visual_output_intent(launcher_state, expected_enabled, monkeypatch):
    """Enable all-partitions spectator mode only for visual output paths."""
    monkeypatch.setattr(sys, "argv", ["script.py"])
    launcher = _launcher_after_output_resolution(device="cpu", **launcher_state)

    launcher._resolve_kit_args({})

    spectator_arg = f"--{ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING}=true"
    assert (spectator_arg in launcher._kit_args) is expected_enabled


def test_explicit_spectator_setting_overrides_visualizer_default(monkeypatch):
    """Preserve an explicit Kit setting when a Kit visualizer is requested."""
    monkeypatch.setattr(sys, "argv", ["script.py"])
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._kit_visualizer = True
    launcher._xr = False
    launcher.device = "cpu"
    explicit_arg = f"--{ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING}=false"

    launcher._resolve_kit_args({"kit_args": explicit_arg})

    assert explicit_arg in launcher._kit_args
    assert f"--{ISAAC_RTX_SHOW_ALL_PARTITIONS_BY_DEFAULT_SETTING}=true" not in launcher._kit_args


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

    names = ("livestream", "xr", "device", "visualizer", "experience", "deterministic", "kit_args", "max_visible_envs")
    for name in names:
        assert parser._option_string_actions[f"--{name}"]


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

    sim_launcher.validate_launch(cfg, vars(parser.parse_args(options)))
    assert cfg.device == expected


def test_macos_without_a_device_runs_on_the_cpu(monkeypatch):
    """macOS has no CUDA, so an omitted --device runs a CUDA task on the CPU."""
    monkeypatch.setattr(sim_launcher, "sys", SimpleNamespace(platform="darwin"))
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    args = parser.parse_args([])
    cfg = SimulationCfg(physics=PhysicsCfg(), device="cuda:0")

    with sim_launcher.launch_simulation(cfg, args):
        assert cfg.device == args.device == "cpu"


def test_visualizer_alias_parsing(monkeypatch):
    """Test that --viz alias maps to visualizer values."""
    parser = argparse.ArgumentParser()
    add_launcher_args(parser)

    args = parser.parse_args(["--viz", "kit,newton"])
    assert args.visualizer_explicit is True
    monkeypatch.setattr(app_module, "KitLauncher", SimulationLauncher)
    cfg = SimulationCfg(device="cpu")
    with sim_launcher.launch_simulation(cfg, args):
        pass
    assert [viewer.backend.visualizer_type for viewer in cfg.visualizer_cfgs] == ["kit", "newton"]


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


@pytest.mark.parametrize(
    ("launcher_args", "livestream_env"),
    [
        pytest.param({"livestream": 1}, "0", id="kwarg"),
        pytest.param(["--livestream", "1"], "0", id="namespace"),
        pytest.param({}, "1", id="env"),
    ],
)
def test_livestream_request_resolves_headless_livestream_launch(
    launcher_args: dict | list[str], livestream_env: str, monkeypatch: pytest.MonkeyPatch
):
    """Each livestream channel enables headless WebRTC streaming; a keyword argument supersedes ``LIVESTREAM``."""
    monkeypatch.setattr(sys, "argv", ["script.py"])
    monkeypatch.setenv("LIVESTREAM", livestream_env)
    monkeypatch.setenv("HEADLESS", "0")
    monkeypatch.delenv("XR", raising=False)
    if isinstance(launcher_args, list):
        parser = argparse.ArgumentParser()
        add_launcher_args(parser)
        launcher_args = vars(parser.parse_args(launcher_args))
    launcher_args["device"] = "cpu"
    launchers = []

    class KitRuntime(KitLauncher):
        def __init__(self, args):
            self._config_resolution(args)
            launchers.append(self)

        def close(self, exit_code=0):
            pass

    monkeypatch.setattr(KitRuntime, "_resolve_experience_file", lambda *_: None)
    monkeypatch.setattr(app_module, "KitLauncher", KitRuntime)
    with sim_launcher.launch_simulation(SimulationCfg(), launcher_args):
        launcher = launchers[0]

    assert launcher._livestream == 1
    assert launcher._headless is True
    assert "omni.kit.livestream.app" in launcher._livestream_args


def _resolve_kit_args(
    monkeypatch: pytest.MonkeyPatch, launcher_args: dict, argv: list[str] | None = None
) -> tuple[list[str], list[str]]:
    monkeypatch.setattr(sys, "argv", ["pytest", *(argv or [])])
    launcher = _launcher_after_output_resolution()
    launcher._resolve_kit_args(launcher_args)
    return sys.argv[1:], launcher._kit_args


@pytest.mark.parametrize("env_value, expected", [("0", "false"), ("1", "true")])
def test_fabric_gpu_interop_env_adds_override(monkeypatch: pytest.MonkeyPatch, env_value: str, expected: str):
    monkeypatch.setenv(kit_launcher_module._FABRIC_GPU_INTEROP_ENV, env_value)

    kit_args, _ = _resolve_kit_args(monkeypatch, {})

    assert kit_args == [
        f"--/physics/fabricUseGPUInterop={expected}",
        "--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=false",
    ]


def test_fabric_gpu_interop_env_rejects_invalid_value(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(kit_launcher_module._FABRIC_GPU_INTEROP_ENV, "false")

    with pytest.raises(ValueError, match="Expected: 0 or 1"):
        _resolve_kit_args(monkeypatch, {})


def test_explicit_kit_setting_takes_precedence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(kit_launcher_module._FABRIC_GPU_INTEROP_ENV, "0")
    explicit_arg = "--/physics/fabricUseGPUInterop=true"

    kit_args, resolved_args = _resolve_kit_args(monkeypatch, {}, [explicit_arg])

    assert kit_args == [
        explicit_arg,
        "--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=false",
    ]
    assert resolved_args == ["--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=false"]


def test_explicit_kit_args_setting_takes_precedence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(kit_launcher_module._FABRIC_GPU_INTEROP_ENV, "0")
    explicit_arg = "--/physics/fabricUseGPUInterop=true"

    kit_args, resolved_args = _resolve_kit_args(monkeypatch, {"kit_args": explicit_arg})

    assert kit_args == [
        explicit_arg,
        "--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=false",
    ]
    assert resolved_args == [
        explicit_arg,
        "--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=false",
    ]


def test_simulation_manager_default_callbacks_disabled(monkeypatch: pytest.MonkeyPatch):
    kit_args, resolved_args = _resolve_kit_args(monkeypatch, {})

    assert kit_args == ["--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=false"]
    assert resolved_args == ["--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=false"]


def test_explicit_simulation_manager_callback_setting_takes_precedence(monkeypatch: pytest.MonkeyPatch):
    explicit_arg = "--/exts/isaacsim.core.simulation_manager/enable_default_callbacks=true"

    kit_args, resolved_args = _resolve_kit_args(monkeypatch, {"kit_args": explicit_arg})

    assert kit_args == [explicit_arg]
    assert resolved_args == [explicit_arg]


def test_physics_selector_selects_core_vbd():
    from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg

    with sim_launcher.launch_simulation(PhysicsCfg(), {"physics": "newton_vbd"}) as physics_cfg:
        assert isinstance(physics_cfg, NewtonCfg)
        assert isinstance(physics_cfg.solver_cfg, VBDSolverCfg)


def test_livestream_injects_kit_visualizer_when_missing(monkeypatch):
    args = argparse.Namespace(livestream=2, visualizer=None)

    monkeypatch.setattr(app_module, "KitLauncher", SimulationLauncher)
    cfg = SimulationCfg(device="cpu")
    with sim_launcher.launch_simulation(cfg, args):
        pass
    assert isinstance(cfg.visualizer_cfgs[0].backend, KitBackendCfg)


def test_livestream_rejects_invalid_environment_value(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LIVESTREAM", "3")

    with pytest.raises(ValueError, match="Invalid livestream mode: 3"):
        with sim_launcher.launch_simulation(SimulationCfg(), {}):
            pass


def test_explicit_experience_requires_isaac_sim_runtime(monkeypatch):
    """An explicit Kit experience starts Kit even with kitless physics."""
    launched = []

    class KitRuntime(SimulationLauncher):
        def __init__(self, args):
            launched.append(args["experience"])

    monkeypatch.setattr(app_module, "KitLauncher", KitRuntime)
    with sim_launcher.launch_simulation(PhysicsCfg(), {"experience": "custom.kit"}):
        pass
    assert launched == ["custom.kit"]


def _resolve_headless_for_case(
    monkeypatch: pytest.MonkeyPatch, launcher_args: dict, cfg_has_kit: bool = False, headless_env: int = 0
) -> tuple[bool, dict]:
    """Resolve headless mode the way ``launch_simulation`` and the Kit launcher do together, without Kit."""
    monkeypatch.setenv("HEADLESS", str(headless_env))
    # XR and LIVESTREAM are read from the environment too, and are routinely exported by people
    # working on these features -- pin them so the parametrization is what decides.
    monkeypatch.delenv("XR", raising=False)
    monkeypatch.delenv("LIVESTREAM", raising=False)
    viewers = [VisualizerCfg(backend=KitBackendCfg())] if cfg_has_kit else []
    result = []

    class KitRuntime(KitLauncher):
        def __init__(self, args):
            self._kit_visualizer = args["kit_visualizer"]
            self._livestream = args["livestream"]
            self._resolve_xr_settings(args)
            self._resolve_headless_settings()
            result.extend((self._headless, args))

        def close(self, exit_code=0):
            pass

    monkeypatch.setattr(app_module, "KitLauncher", KitRuntime)
    with sim_launcher.launch_simulation(SimulationCfg(visualizer_cfgs=viewers), launcher_args):
        return tuple(result)


_XR_KIT = {"xr": True, "visualizer": ["kit"]}


@pytest.mark.parametrize(
    "launcher_args, headless_env, livestream, expected_headless",
    [
        # XR keeps the window of '--viz kit'.
        (_XR_KIT, 0, 0, False),
        # XR without '--viz kit' auto-starts headless, even if the task config lists a Kit visualizer.
        ({"xr": True}, 0, 0, True),
        # ...but an explicit '--viz kit' cannot override HEADLESS=1.
        (_XR_KIT, 1, 0, True),
        # Livestreaming forces headless.
        (_XR_KIT, 0, 1, True),
        ({}, 0, 1, True),
    ],
)
def test_xr_without_kit_visualizer_forces_headless(
    launcher_args: dict,
    headless_env: int,
    livestream: int,
    expected_headless: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test that enabling XR runs headless unless ``--viz kit`` selects the Kit visualizer.

    ``HEADLESS=1`` / livestreaming keep forcing headless even with it. Resolution is exercised
    directly to avoid launching Isaac Sim; what the resolved state then publishes is asserted by
    :func:`test_load_extensions_publishes_has_gui_setting`.
    """
    args = {**launcher_args, "livestream": livestream}

    headless, _ = _resolve_headless_for_case(monkeypatch, args, headless_env=headless_env)

    assert headless is expected_headless


def test_launch_simulation_preserves_failure_exit_code(monkeypatch: pytest.MonkeyPatch):
    close_args = {}

    class _FakeKitLauncher(SimulationLauncher):
        def close(self, exit_code: int = 0) -> None:
            close_args["exit_code"] = exit_code

    monkeypatch.setattr(app_module, "KitLauncher", _FakeKitLauncher)

    with pytest.raises(RuntimeError, match="sentinel"):
        with sim_launcher.launch_simulation(sim_launcher.PhysxCfg(), argparse.Namespace()):
            raise RuntimeError("sentinel")

    assert close_args == {"exit_code": 1}


def test_launch_simulation_auto_enables_kit_camera_without_launcher_args(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LIVESTREAM", raising=False)
    received_args = {}

    class _FakeKitLauncher(SimulationLauncher):
        def __init__(self, launcher_args):
            received_args.update(launcher_args)

    monkeypatch.setattr(app_module, "KitLauncher", _FakeKitLauncher)

    with sim_launcher.launch_simulation(SimpleNamespace(physics=PhysicsCfg(), camera=CameraCfg(prim_path="/Camera"))):
        pass

    assert received_args["enable_cameras"] is True


def test_preloaded_torch_cuda_is_initialized_before_kit(monkeypatch: pytest.MonkeyPatch):
    """Drain PyTorch's queued CUDA checks before Kit can change visible device indices."""
    init_calls = []
    torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_initialized=lambda: False,
            init=lambda: init_calls.append(True),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._deferred_cuda_device_id = 0

    launcher._initialize_preloaded_torch_cuda()

    assert init_calls == [True]


def test_cuda_initialization_remains_deferred_when_torch_is_not_loaded(monkeypatch: pytest.MonkeyPatch):
    """Do not import PyTorch solely to initialize CUDA before Kit."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._deferred_cuda_device_id = 0

    launcher._initialize_preloaded_torch_cuda()

    assert "torch" not in sys.modules


@pytest.mark.parametrize(
    "visualizer, headless_env, expected_headless",
    [
        (["kit", "newton"], 0, False),
        (["rerun"], 0, True),
        # a Kit visualizer only a video records from (``--video viz:kit``) is not selected, and records headless
        ([], 0, True),
        (["kit"], 1, True),
    ],
    ids=["kit-selected", "kit-unselected", "kit-only-records", "HEADLESS=1"],
)
def test_kit_runs_windowed_only_for_a_selected_kit_visualizer(
    monkeypatch: pytest.MonkeyPatch, visualizer: list[str], headless_env: int, expected_headless: bool
):
    """Kit opens a window only when ``--viz`` selects the Kit visualizer, never with ``HEADLESS=1``.

    The SimulationApp config also keeps a thread limit through config resolution.
    """
    monkeypatch.setenv("HEADLESS", str(headless_env))
    monkeypatch.setenv("LIVESTREAM", "0")
    monkeypatch.setenv("XR", "0")
    launcher = KitLauncher.__new__(KitLauncher)
    monkeypatch.setattr(launcher, "_resolve_experience_file", lambda _launcher_args: None)

    launcher._config_resolution({"device": "cpu", "limit_cpu_threads": 1, "visualizer": visualizer})

    assert launcher._sim_app_config["headless"] is expected_headless
    assert launcher._sim_app_config["limit_cpu_threads"] == 1


class _DummySettings:
    def __init__(self):
        self.values = {}

    def set(self, path: str, value) -> None:
        self.values[path] = value


@pytest.mark.parametrize("deterministic", [True, False])
def test_load_extensions_publishes_deterministic_setting(monkeypatch: pytest.MonkeyPatch, deterministic: bool):
    """Publish ``/isaaclab/render/deterministic`` from ``_load_extensions``."""
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._deterministic_rendering = deterministic
    launcher._python_logging_level = logging.ERROR
    launcher._headless = True
    launcher._livestream = 0
    launcher._enable_cameras = False
    launcher._offscreen_render = False
    launcher._render_viewport = False
    launcher._xr = False
    launcher._video_enabled = False
    launcher._anim_recording = None

    settings = _DummySettings()
    monkeypatch.setattr(kit_launcher_module, "get_settings_manager", lambda: settings)
    monkeypatch.setattr(kit_launcher_module, "apply_python_logging_level", lambda _level: None)

    launcher._load_extensions()

    assert settings.values["/isaaclab/render/deterministic"] is deterministic


@pytest.mark.parametrize(
    ("headless", "livestream", "xr", "expected_has_gui", "expected_xr_auto_start"),
    [
        pytest.param(False, 0, False, True, False, id="local-window"),
        pytest.param(True, 0, False, False, False, id="headless"),
        pytest.param(True, 1, False, True, False, id="livestream"),
        pytest.param(True, 0, True, True, True, id="xr"),
        # XR with a window: the operator starts the session, so it must not auto-start.
        pytest.param(False, 0, True, True, False, id="xr-windowed"),
        # ...but a windowless XR run must, however that windowless state was reached.
        pytest.param(True, 1, True, True, True, id="xr-livestream"),
    ],
)
def test_load_extensions_publishes_has_gui_setting(
    monkeypatch: pytest.MonkeyPatch,
    headless: bool,
    livestream: int,
    xr: bool,
    expected_has_gui: bool,
    expected_xr_auto_start: bool,
):
    """Publish the GUI and XR auto-start state consumed by SimulationContext and the teleop stack.

    Asserted at the publication site rather than by recomputing the expression, so that changing
    what is published fails here instead of silently agreeing with a restated formula.
    """
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._deterministic_rendering = False
    launcher._python_logging_level = logging.ERROR
    launcher._headless = headless
    launcher._livestream = livestream
    launcher._enable_cameras = False
    launcher._offscreen_render = False
    launcher._render_viewport = False
    launcher._xr = xr
    launcher._video_enabled = False
    launcher._anim_recording = None

    settings = _DummySettings()
    monkeypatch.setattr(kit_launcher_module, "get_settings_manager", lambda: settings)
    monkeypatch.setattr(kit_launcher_module, "apply_python_logging_level", lambda _level: None)

    launcher._load_extensions()

    assert settings.values["/isaaclab/has_gui"] is expected_has_gui
    assert settings.values["/isaaclab/xr/auto_start"] is expected_xr_auto_start


@pytest.mark.parametrize("visible", [True, False])
def test_toolbar_play_button_toggles_and_stop_button_is_detached(monkeypatch: pytest.MonkeyPatch, visible: bool):
    """The play button follows *visible*; hiding the stop button also removes it from its group for good."""
    play_button = SimpleNamespace(visible=None, enabled=None)
    stop_button = SimpleNamespace(visible=None, enabled=None)
    group = SimpleNamespace(_play_button=play_button, _stop_button=stop_button)
    toolbar = SimpleNamespace(
        get_instance=lambda: SimpleNamespace(_builtin_tools=SimpleNamespace(_play_button_group=group))
    )
    # ``import omni.kit.widget.toolbar`` binds the top-level fake and reaches the toolbar through its attributes
    widget = SimpleNamespace(toolbar=toolbar)
    kit = SimpleNamespace(widget=widget)
    omni = SimpleNamespace(kit=kit)
    for name, module in {
        "omni": omni,
        "omni.kit": kit,
        "omni.kit.widget": widget,
        "omni.kit.widget.toolbar": toolbar,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._headless = False
    launcher._livestream = 0

    launcher._set_toolbar_button_visible("_play_button", visible)
    launcher._set_toolbar_button_visible("_stop_button", False)

    assert (play_button.visible, play_button.enabled) == (visible, visible)
    assert (stop_button.visible, stop_button.enabled) == (False, False)
    assert group._play_button is play_button
    assert group._stop_button is None


def test_toolbar_is_untouched_when_headless_without_livestream(monkeypatch: pytest.MonkeyPatch):
    """A truly headless app has no toolbar widget, so the toolbar module is never imported."""
    monkeypatch.setitem(sys.modules, "omni.kit.widget.toolbar", None)  # importing it would raise
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._headless = True
    launcher._livestream = 0

    launcher._set_toolbar_button_visible("_stop_button", False)


def test_selection_rejects_negative_max_visible_envs():
    with pytest.raises(ValueError, match="non-negative"):
        with sim_launcher.launch_simulation(PhysicsCfg(), {"visualizer": ["viser"], "max_visible_envs": -5}):
            pass


@pytest.mark.parametrize(
    "value, expected",
    [("none", []), ("kit, newton_gl", ValueError), ("none,kit", ValueError)],
    ids=["none-is-no-selection", "spaces", "none-with-others"],
)
def test_visualizer_selection_validates_names(value: str, expected, monkeypatch):
    if expected is ValueError:
        with pytest.raises(ValueError):
            with sim_launcher.launch_simulation(SimulationCfg(), {"visualizer": value}):
                pass
    else:
        monkeypatch.setattr(app_module, "KitLauncher", SimulationLauncher)
        cfg = SimulationCfg(device="cpu")
        with sim_launcher.launch_simulation(cfg, {"visualizer": value}):
            assert cfg.visualizer_cfgs == expected


def test_visualizer_csv_does_not_swallow_hydra_overrides():
    parser = argparse.ArgumentParser(add_help=False)
    sim_launcher.add_launcher_args(parser)

    args, hydra_args = parser.parse_known_args(
        ["--visualizer", "kit,newton_gl,rerun,viser", "presets=newton_mjwarp", "env.episode_length=10"]
    )

    assert args.visualizer == ["kit", "newton_gl", "rerun", "viser"]
    assert hydra_args == ["presets=newton_mjwarp", "env.episode_length=10"]


def test_matrix_empty_dict_resolves_headless(monkeypatch: pytest.MonkeyPatch):
    # tools that launch Kit only to reach an extension API pass no visualizer, and must stay headless
    headless, _ = _resolve_headless_for_case(monkeypatch, {})
    assert headless is True


def test_matrix_viz_kit_dict_resolves_windowed(monkeypatch: pytest.MonkeyPatch):
    # a Kit viewport only exists when the launcher is told to create it
    headless, args = _resolve_headless_for_case(monkeypatch, {"visualizer": ["kit"]})
    assert headless is False
    assert args["visualizer"] == ["kit"]


def _new_launcher_for_experience_check():
    launcher = KitLauncher.__new__(KitLauncher)
    launcher._enable_cameras = False
    launcher._headless = False
    launcher._xr = False
    launcher._deterministic_rendering = False
    return launcher


def test_rejects_custom_experience_with_isaacsim_full_dependency_and_livestream(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    experience = tmp_path / "merged.kit"
    experience.write_text('[dependencies]\n"isaaclab.python" = {}\n"isaacsim.exp.full" = {}\n', encoding="utf-8")
    monkeypatch.setenv("EXP_PATH", str(tmp_path))
    launcher = _new_launcher_for_experience_check()
    launcher._livestream = 2

    with pytest.raises(ValueError, match="depends on 'isaacsim.exp.full'"):
        launcher._resolve_experience_file({"experience": str(experience)})


def test_allows_isaacsim_full_streaming_experience_when_livestream_disabled(tmp_path, monkeypatch: pytest.MonkeyPatch):
    experience = tmp_path / "isaacsim.exp.full.streaming.kit"
    experience.write_text('[dependencies]\n"isaacsim.exp.full" = {}\n', encoding="utf-8")
    monkeypatch.setenv("EXP_PATH", str(tmp_path))
    launcher = _new_launcher_for_experience_check()
    launcher._livestream = 0

    launcher._resolve_experience_file({"experience": str(experience)})

    assert launcher._sim_experience_file == str(experience)


def test_constructor_reports_missing_isaac_sim(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(kit_launcher_module, "SimulationApp", None)

    monkeypatch.setattr(kit_launcher_module, "has_kit", lambda: False)
    with pytest.raises(SystemExit):
        KitLauncher()


def test_is_available_reflects_simulation_app_presence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(kit_launcher_module, "SimulationApp", None)
    assert KitLauncher.is_available() is False

    monkeypatch.setattr(kit_launcher_module, "SimulationApp", object())
    assert KitLauncher.is_available() is True


def test_close_pumps_the_app_before_closing():
    """Drain callbacks before closing Kit."""
    calls = []
    previous_handler = signal.getsignal(signal.SIGINT)

    def update():
        assert signal.getsignal(signal.SIGINT) == signal.SIG_DFL
        calls.append("update")

    def close(exit_code):
        calls.append(exit_code)

    launcher = KitLauncher.__new__(KitLauncher)
    launcher._app = SimpleNamespace(update=update, close=close)

    launcher.close(exit_code=3)

    assert calls == ["update", 3]
    assert signal.getsignal(signal.SIGINT) is previous_handler
