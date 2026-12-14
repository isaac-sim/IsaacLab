# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import isaaclab
from isaaclab.benchmark import (
    BenchmarkLauncherConfig,
    BenchmarkOutputConfig,
    BenchmarkPlayRequest,
    BenchmarkResult,
    BenchmarkRuntimeRequest,
    BenchmarkStartupRequest,
    BenchmarkTrainingRequest,
    dispatch,
)
from isaaclab.benchmark.entrypoints import startup
from isaaclab.benchmark.entrypoints.backends.rl_games.registry import register_scoped_rl_games_environment


def test_training_request_builds_complete_cli() -> None:
    request = BenchmarkTrainingRequest(
        backend="rsl_rl",
        task="Isaac-Cartpole-Direct",
        agent="custom_agent",
        num_envs=64,
        seed=7,
        max_iterations=10,
        warmup_steps=12,
        ray_proc_id=4,
        video=True,
        video_length=100,
        video_interval=500,
        ema_alpha=0.2,
        keep_series=False,
        check_success=True,
        success_threshold=0.8,
        success_window=5,
        measure_synchronized_step_breakdown=True,
        presets=("newton_mjwarp", "newton_warp"),
        backend_args=("--resume",),
        hydra_args=("env.scene.num_envs=32",),
        output=BenchmarkOutputConfig(path=Path("/tmp/results"), formatters=("schema", "summary")),
        launcher=BenchmarkLauncherConfig(
            device="cuda:1",
            visualizers=(),
            kit_args="--ext-folder=/tmp/extensions",
        ),
    )

    assert dispatch._request_argv(request) == [
        "--task",
        "Isaac-Cartpole-Direct",
        "--num_envs",
        "64",
        "--seed",
        "7",
        "--agent",
        "custom_agent",
        "--max_iterations",
        "10",
        "--warmup_steps",
        "12",
        "--ray-proc-id",
        "4",
        "--video",
        "--video_length",
        "100",
        "--video_interval",
        "500",
        "--ema_alpha",
        "0.2",
        "--no_series",
        "--check_success",
        "--success_threshold",
        "0.8",
        "--success_window",
        "5",
        "--measure_sync_step",
        "--output_path",
        "/tmp/results",
        "--benchmark_formatter",
        "schema,summary",
        "--device",
        "cuda:1",
        "--kit_args=--ext-folder=/tmp/extensions",
        "--resume",
        "presets=newton_mjwarp,newton_warp",
        "env.scene.num_envs=32",
    ]


def test_runtime_request_uses_runtime_defaults() -> None:
    request = BenchmarkRuntimeRequest(task="Isaac-Cartpole-Direct")

    assert dispatch._request_argv(request) == [
        "--task",
        "Isaac-Cartpole-Direct",
        "--num_steps",
        "1000",
        "--warmup_steps",
        "50",
        "--output_path",
        ".",
        "--benchmark_formatter",
        "schema",
    ]


@pytest.mark.parametrize("backend", ["rsl_rl", "rl_games", "skrl", "sb3"])
def test_play_request_uses_backend_arguments(backend: str, monkeypatch) -> None:
    request = BenchmarkPlayRequest(
        backend=backend,
        task="Isaac-Cartpole-Direct",
        num_steps=7,
        warmup_steps=12,
        backend_args=("--video", "--video_length", "37"),
    )

    argv = dispatch._request_argv(request)
    monkeypatch.setattr(sys, "argv", ["benchmark", *argv])
    entrypoint = importlib.import_module(dispatch._workflow_module("play", backend))
    args, remaining_args = entrypoint._parse_args(argv)

    assert argv[argv.index("--num_steps") + 1] == "7"
    assert args.num_steps == 7
    assert argv[argv.index("--warmup_steps") + 1] == "12"
    assert args.warmup_steps == 12
    assert args.video == "viz"
    assert args.video_length == 37
    assert args.frontend == "torch"
    assert remaining_args == []


@pytest.mark.parametrize("configured_output_dir", [None, "/tmp/custom-videos"])
def test_play_backend_configures_video_before_environment_creation(
    monkeypatch, tmp_path, configured_output_dir
) -> None:
    class VideoConfigured(Exception):
        pass

    entrypoint = importlib.import_module(dispatch._workflow_module("play", "rsl_rl"))
    monkeypatch.setattr(entrypoint.common, "resolve_play_checkpoint", lambda *args: "/tmp/checkpoint")
    monkeypatch.setattr(entrypoint.common, "check_video_extra_installed", lambda: None)  # moviepy is optional
    monkeypatch.setattr(entrypoint.common, "check_video_extra_installed", lambda: None)  # moviepy is optional

    import isaaclab.app as app

    @contextlib.contextmanager
    def launch_simulation(env_cfg, args):
        # the launch resolves the recorder source against the visualizer selection
        assert [recorder.source for recorder in env_cfg.video_recorders] == ["viz"]
        if configured_output_dir is not None:
            env_cfg.video_recorders[0].output_dir = configured_output_dir
        yield

    def create_environment(task, cfg, args, *, convert_marl_to_single_agent):
        assert convert_marl_to_single_agent is True
        recorder = cfg.video_recorders[0]
        expected_output_dir = configured_output_dir or str(tmp_path / "videos" / "play")
        assert recorder.output_dir == expected_output_dir
        assert recorder.video_length == 37
        raise VideoConfigured

    monkeypatch.setattr(app, "launch_simulation", launch_simulation)
    monkeypatch.setattr(entrypoint.common, "create_isaaclab_env", create_environment)

    with pytest.raises(VideoConfigured):
        entrypoint.run(
            [
                "--task",
                "Isaac-Cartpole-Direct",
                "--checkpoint",
                "/tmp/checkpoint",
                "--output_path",
                str(tmp_path),
                "--video",
                "--video_length",
                "37",
            ]
        )


@pytest.mark.parametrize("workflow", ["runtime", "startup"])
def test_task_workflow_help_does_not_require_task(workflow: str, monkeypatch, capsys) -> None:
    entrypoint = importlib.import_module(f"isaaclab.benchmark.entrypoints.{workflow}")
    monkeypatch.setattr(sys, "argv", ["isaaclab", "benchmark", workflow, "--help"])

    with pytest.raises(SystemExit) as exc_info:
        entrypoint._parse_args(["--help"])

    assert exc_info.value.code == 0
    assert "--task" in capsys.readouterr().out


def test_request_dispatches_to_library_module(monkeypatch) -> None:
    request = BenchmarkRuntimeRequest(task="Isaac-Cartpole-Direct", num_steps=1, warmup_steps=0)
    expected = BenchmarkResult(bundle=object(), output_paths=(Path("result.json"),))
    received: list[str] = []
    caller_argv = ["caller.py", "--unrelated"]
    expected_argv = dispatch._request_argv(request)
    monkeypatch.setattr(dispatch.sys, "argv", caller_argv)

    def fake_import_module(module_name: str):
        assert module_name == "isaaclab.benchmark.entrypoints.runtime"

        def fake_run(argv: list[str]):
            assert argv == expected_argv
            assert dispatch.sys.argv == [caller_argv[0], *expected_argv]
            received.extend(argv)
            dispatch.sys.argv = ["benchmark.py", "hydra.override=true"]
            return expected

        return SimpleNamespace(run=fake_run)

    monkeypatch.setattr(dispatch.importlib, "import_module", fake_import_module)

    assert dispatch.run_benchmark_request(request) is expected
    assert dispatch.sys.argv is caller_argv
    assert received[:6] == [
        "--task",
        "Isaac-Cartpole-Direct",
        "--num_steps",
        "1",
        "--warmup_steps",
        "0",
    ]


def test_success_check_rejects_unsupported_backend() -> None:
    request = BenchmarkTrainingRequest(backend="sb3", task="Isaac-Cartpole-Direct", check_success=True)

    with pytest.raises(ValueError, match="check_success is not supported"):
        dispatch._request_argv(request)


def test_startup_source_prefixes_include_installed_package_root() -> None:
    package_root = Path(isaaclab.__file__).resolve().parent

    assert package_root in map(Path, startup._isaaclab_source_prefixes())


def test_rl_games_registry_cleanup_restores_previous_values() -> None:
    vecenv = SimpleNamespace(
        vecenv_config={"IsaacRlgWrapper": "previous-wrapper"},
        register=lambda name, value: vecenv.vecenv_config.__setitem__(name, value),
    )
    env_configurations = SimpleNamespace(
        configurations={"rlgpu": "previous-environment"},
        register=lambda name, value: env_configurations.configurations.__setitem__(name, value),
    )
    environment = object()
    factory = object()

    restore = register_scoped_rl_games_environment(vecenv, env_configurations, environment, factory)

    assert vecenv.vecenv_config["IsaacRlgWrapper"] is factory
    assert env_configurations.configurations["rlgpu"]["env_creator"]() is environment

    restore()

    assert vecenv.vecenv_config["IsaacRlgWrapper"] == "previous-wrapper"
    assert env_configurations.configurations["rlgpu"] == "previous-environment"


def test_rl_games_registry_cleanup_removes_new_values() -> None:
    vecenv = SimpleNamespace(vecenv_config={})
    vecenv.register = lambda name, value: vecenv.vecenv_config.__setitem__(name, value)
    env_configurations = SimpleNamespace(configurations={})
    env_configurations.register = lambda name, value: env_configurations.configurations.__setitem__(name, value)

    restore = register_scoped_rl_games_environment(vecenv, env_configurations, object(), object())
    restore()

    assert "IsaacRlgWrapper" not in vecenv.vecenv_config
    assert "rlgpu" not in env_configurations.configurations


def test_cli_dispatch_fuses_option_like_kit_args(monkeypatch) -> None:
    received: list[str] = []
    module = SimpleNamespace(run=lambda argv: received.extend(argv))
    monkeypatch.setattr(dispatch.importlib, "import_module", lambda module_name: module)

    assert dispatch.run_benchmark_cli(["runtime", "--kit_args", "--ext-folder=/tmp/extensions", "--device", "cpu"]) == 0
    assert received == ["--kit_args=--ext-folder=/tmp/extensions", "--device", "cpu"]


@pytest.mark.parametrize("workflow", ["training", "play"])
@pytest.mark.parametrize("backend", ["rl_games", "rsl_rl", "sb3", "skrl"])
def test_backend_entrypoints_close_environment_when_wrapping_fails(
    workflow: str, backend: str, monkeypatch, tmp_path
) -> None:
    """Every RL backend entrypoint closes the created environment when a later setup step fails."""

    class WrappingFailed(Exception):
        pass

    class _Environment:
        closed = False

        def close(self) -> None:
            self.closed = True

        def __getattr__(self, name: str):
            raise WrappingFailed(name)

    entrypoint = importlib.import_module(dispatch._workflow_module(workflow, backend))
    monkeypatch.setattr(entrypoint.common, "resolve_play_checkpoint", lambda *args: "/tmp/checkpoint")

    import isaaclab.app as app

    @contextlib.contextmanager
    def launch_simulation(env_cfg, args):
        yield

    created: list[_Environment] = []

    def create_environment(*args, **kwargs):
        created.append(_Environment())
        return created[-1]

    monkeypatch.setattr(app, "launch_simulation", launch_simulation)
    monkeypatch.setattr(entrypoint.common, "create_isaaclab_env", create_environment)
    monkeypatch.chdir(tmp_path)

    argv = ["--task", "Isaac-Cartpole-Direct", "--output_path", str(tmp_path)]
    if workflow == "play":
        argv += ["--checkpoint", "/tmp/checkpoint"]
    with pytest.raises(WrappingFailed):
        entrypoint.run(argv)

    assert len(created) == 1
    assert created[0].closed


@pytest.mark.parametrize("deterministic", [False, True])
def test_rsl_training_benchmark_scopes_cudnn_autotuning(deterministic: bool, monkeypatch, tmp_path) -> None:
    """The RSL-RL benchmark scopes autotuning according to the determinism request."""
    import torch

    import isaaclab.app as app

    class EnvironmentCreationStopped(Exception):
        pass

    def create_environment(*args, **kwargs):
        assert torch.backends.cudnn.benchmark is (not deterministic)
        raise EnvironmentCreationStopped

    entrypoint = importlib.import_module(dispatch._workflow_module("training", "rsl_rl"))
    monkeypatch.setattr(app, "launch_simulation", lambda *args: contextlib.nullcontext())
    monkeypatch.setattr(entrypoint.common, "create_isaaclab_env", create_environment)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", deterministic)
    monkeypatch.setattr(sys, "argv", ["benchmark"])
    monkeypatch.chdir(tmp_path)

    argv = ["--task", "Isaac-Cartpole-Direct", "--output_path", str(tmp_path)]
    if deterministic:
        argv.append("--deterministic")
    with pytest.raises(EnvironmentCreationStopped):
        entrypoint.run(argv)

    assert torch.backends.cudnn.benchmark is deterministic


def test_invalid_rsl_request_preserves_torch_backend_state() -> None:
    """A rejected in-process request does not mutate its caller's Torch configuration."""
    import torch

    original = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    caller_state = (False, False, True, True)
    try:
        torch.backends.cuda.matmul.allow_tf32 = caller_state[0]
        torch.backends.cudnn.allow_tf32 = caller_state[1]
        torch.backends.cudnn.deterministic = caller_state[2]
        torch.backends.cudnn.benchmark = caller_state[3]
        request = BenchmarkTrainingRequest(backend="rsl_rl", task="Isaac-Cartpole-Direct", warmup_steps=-1)

        with pytest.raises(ValueError, match="rejected the benchmark request"):
            dispatch.run_benchmark_request(request)

        assert (
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
        ) == caller_state
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original[0]
        torch.backends.cudnn.allow_tf32 = original[1]
        torch.backends.cudnn.deterministic = original[2]
        torch.backends.cudnn.benchmark = original[3]


@pytest.mark.parametrize("entry", ["request", "cli"])
def test_deterministic_training_run_restores_caller_determinism(entry: str, monkeypatch) -> None:
    """An in-process training benchmark that enables PyTorch determinism leaves the caller's settings on return."""
    import torch

    from isaaclab.utils.seed import configure_seed

    def run(argv: list[str]) -> BenchmarkResult:
        configure_seed(0, torch_deterministic=True)
        return BenchmarkResult(bundle=object(), output_paths=())

    monkeypatch.setitem(sys.modules, dispatch._workflow_module("training", "rsl_rl"), SimpleNamespace(run=run))
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        if entry == "request":
            dispatch.run_benchmark_request(BenchmarkTrainingRequest(backend="rsl_rl", task="Isaac-Cartpole"))
        else:
            assert dispatch.run_training_cli(["--rl_library", "rsl_rl"]) == 0
        assert torch.are_deterministic_algorithms_enabled() == deterministic
        assert torch.backends.cudnn.benchmark
        assert not torch.backends.cudnn.deterministic
    finally:
        torch.use_deterministic_algorithms(deterministic)


@pytest.mark.parametrize("workflow", ["runtime", "startup"])
def test_non_rl_request_does_not_import_seed_utilities(workflow: str, monkeypatch) -> None:
    """Non-RL workflows run without importing torch-backed seed utilities, so their import timing stays honest."""
    expected = BenchmarkResult(bundle=object(), output_paths=())
    monkeypatch.setitem(
        sys.modules, dispatch._workflow_module(workflow, None), SimpleNamespace(run=lambda argv: expected)
    )
    # a ``None`` entry makes any import of the module raise ImportError
    monkeypatch.setitem(sys.modules, "isaaclab.utils.seed", None)
    request = (
        BenchmarkStartupRequest(task="Isaac-Cartpole-Direct")
        if workflow == "startup"
        else BenchmarkRuntimeRequest(task="Isaac-Cartpole-Direct")
    )

    assert dispatch.run_benchmark_request(request) is expected


def test_rl_request_scopes_torch_determinism(monkeypatch) -> None:
    """Training requests still enter the determinism-restoring scope."""
    import contextlib

    import isaaclab.utils.seed as seed

    entered: list[bool] = []

    @contextlib.contextmanager
    def scope():
        entered.append(True)
        yield

    monkeypatch.setattr(seed, "preserve_torch_determinism", scope)
    expected = BenchmarkResult(bundle=object(), output_paths=())
    monkeypatch.setitem(
        sys.modules, dispatch._workflow_module("training", "rsl_rl"), SimpleNamespace(run=lambda argv: expected)
    )

    dispatch.run_benchmark_request(BenchmarkTrainingRequest(backend="rsl_rl", task="Isaac-Cartpole"))

    assert entered == [True]
