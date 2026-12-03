# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for reusable unified reinforcement learning entrypoints."""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import os
import signal
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gymnasium as gym
import numpy as np
import pytest
import torch
import yaml
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from isaaclab import cli
from isaaclab.envs import DirectMARLEnvCfg, DirectRLEnvCfg

from isaaclab_rl.entrypoints import (
    PlaybackRequest,
    SimpleAgentRequest,
    TrainingRequest,
    api,
    common,
    dispatch,
    simple_agents,
)
from isaaclab_rl.entrypoints.backends import play_rlinf, train_rlinf
from isaaclab_rl.entrypoints.simple_agents import create_random_action_policy, create_zero_action_policy


@pytest.mark.parametrize(
    ("statement", "unexpected_modules"),
    [
        ("import isaaclab_rl", ["isaaclab_rl.entrypoints", "torch"]),
        ("import isaaclab_rl.entrypoints.backends", ["torch"]),
        ("import isaaclab_rl.entrypoints.common", ["isaaclab.envs.direct_marl_env", "moviepy"]),
        # the LEAPP runtime must only load once the simulation has launched
        ("import isaaclab_rl.entrypoints.backends.export_rsl_rl", ["leapp", "isaaclab.utils.leapp"]),
        ("import isaaclab_rl.rl_games", ["isaaclab_rl.rl_games.rl_games", "rl_games", "torch"]),
        ("import isaaclab_rl.rl_games.pbt", ["isaaclab_rl.rl_games.pbt.pbt", "rl_games", "torch"]),
        ("import isaaclab_rl.rsl_rl", ["isaaclab_rl.rsl_rl.vecenv_wrapper", "rsl_rl", "torch"]),
        ("import isaaclab_rl.utils", ["torch"]),
        # resolves through isaaclab_rl.entrypoints, so it also covers importing that package directly
        (
            "from isaaclab_rl import run_play_cli",
            ["isaaclab_rl.entrypoints.multigpu", "torch"],
        ),
    ],
)
def test_public_namespaces_do_not_import_unrelated_frameworks(statement: str, unexpected_modules: list[str]) -> None:
    """Importing public namespaces must not eagerly load unrelated RL frameworks."""
    unexpected_modules_literal = repr(unexpected_modules)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"{statement}; import sys; "
            f"unexpected = [name for name in {unexpected_modules_literal} if name in sys.modules]; "
            "assert not unexpected, f'Unexpected eager imports: {unexpected}'",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_zero_agent_infers_finite_manager_actions() -> None:
    """The zero agent holds absolute task-space targets and zeros all other action terms."""

    class DifferentialInverseKinematicsAction:
        action_dim = 7
        cfg = SimpleNamespace(controller=SimpleNamespace(use_relative_mode=False, command_type="pose"))
        _scale = torch.tensor([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0])
        _offset = torch.tensor([0.2, -0.4, 0.6, 0.0, 0.0, 0.0, 0.0])

        def _compute_frame_pose(self):
            return torch.tensor([[2.0, 4.0, 6.0]]), torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    class RMPFlowAction:
        action_dim = 7
        cfg = SimpleNamespace(use_relative_mode=False)
        _scale = torch.ones(7)

        def _compute_frame_pose(self):
            return torch.tensor([[3.0, 2.0, 1.0]]), torch.tensor([[0.0, 0.0, 1.0, 0.0]])

    class PinkInverseKinematicsAction:
        action_dim = 16
        cfg = SimpleNamespace(target_eef_link_names={"left": "left_hand", "right": "right_hand"})
        _hand_joint_ids = [1, 3]
        _num_frame_tasks = 2

        def __init__(self):
            body_poses = torch.tensor(
                [
                    [
                        [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0],
                        [4.0, 5.0, 6.0, 0.0, 0.0, 1.0, 0.0],
                    ]
                ]
            )
            self._asset = SimpleNamespace(
                find_bodies=lambda expressions, preserve_order: ([1, 0], ["left_hand", "right_hand"]),
                data=SimpleNamespace(
                    body_link_pose_w=SimpleNamespace(torch=body_poses),
                    joint_pos=SimpleNamespace(torch=torch.tensor([[0.1, 0.2, 0.3, 0.4]])),
                ),
            )

    class OperationalSpaceControllerAction:
        action_dim = 7
        raw_actions = torch.zeros(1, 7)
        _pose_abs_idx = 0
        _position_scale = torch.ones(3)
        _orientation_scale = torch.ones(4)
        _task_frame_pose_b = None
        _ee_pose_b = torch.tensor([[9.0, 8.0, 7.0, 0.0, 1.0, 0.0, 0.0]])

        def _compute_ee_pose(self):
            pass

        def _compute_task_frame_pose(self):
            pass

    class JointAction:
        action_dim = 2

    terms = {
        "diff_ik": DifferentialInverseKinematicsAction(),
        "rmpflow": RMPFlowAction(),
        "pink": PinkInverseKinematicsAction(),
        "osc": OperationalSpaceControllerAction(),
        "joints": JointAction(),
    }
    manager = SimpleNamespace(
        action=torch.empty(1, sum(term.action_dim for term in terms.values())),
        active_terms=list(terms),
        get_term=terms.__getitem__,
    )
    unwrapped = SimpleNamespace(
        action_manager=manager,
        scene=SimpleNamespace(env_origins=torch.tensor([[1.0, 1.0, 1.0]])),
    )

    actions = create_zero_action_policy(SimpleNamespace(unwrapped=unwrapped))()

    expected_pink_poses = torch.tensor(
        [[[3.0, 4.0, 5.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0]]]
    ).flatten(start_dim=1)
    expected = torch.cat(
        (
            torch.tensor([[0.9, 2.2, 2.7, 0.0, 0.0, 0.0, 1.0]]),
            torch.tensor([[3.0, 2.0, 1.0, 0.0, 0.0, 1.0, 0.0]]),
            expected_pink_poses,
            torch.tensor([[0.2, 0.4]]),
            OperationalSpaceControllerAction._ee_pose_b,
            torch.zeros(1, 2),
        ),
        dim=-1,
    )

    assert torch.equal(actions, expected)
    assert torch.isfinite(actions).all()


def test_zero_agent_rejects_non_finite_inferred_actions() -> None:
    """The zero agent stops before a non-finite inferred action reaches the environment."""

    class DifferentialInverseKinematicsAction:
        action_dim = 7
        cfg = SimpleNamespace(controller=SimpleNamespace(use_relative_mode=False, command_type="pose"))
        _scale = torch.ones(7)
        _offset = torch.zeros(7)

        def _compute_frame_pose(self):
            return torch.full((1, 3), torch.nan), torch.tensor([[0.0, 0.0, 0.0, 1.0]])

    term = DifferentialInverseKinematicsAction()
    manager = SimpleNamespace(
        action=torch.empty(1, term.action_dim),
        active_terms=["ik"],
        get_term=lambda name: term,
    )
    unwrapped = SimpleNamespace(action_manager=manager)
    policy = create_zero_action_policy(SimpleNamespace(unwrapped=unwrapped))

    with pytest.raises(RuntimeError, match="inferred non-finite actions"):
        policy()


def test_zero_agent_supports_composite_direct_action_spaces() -> None:
    """Direct environments receive tensorized zeros matching composite action spaces."""
    action_space = gym.spaces.Dict(
        {
            "continuous": gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            "discrete": gym.spaces.Discrete(3),
        }
    )
    unwrapped = SimpleNamespace(
        action_manager=None,
        cfg=DirectRLEnvCfg(),
        single_action_space=action_space,
        device="cpu",
        num_envs=2,
    )

    actions = create_zero_action_policy(SimpleNamespace(unwrapped=unwrapped))()

    assert torch.equal(actions["continuous"], torch.zeros(2, 2))
    assert torch.equal(actions["discrete"], torch.zeros(2, 1, dtype=torch.int64))


@pytest.mark.parametrize("policy_name", ["zero", "random"])
def test_simple_agents_support_direct_multi_agent_action_spaces(policy_name: simple_agents.PolicyName) -> None:
    """Direct MARL playback receives batched actions for every agent from either policy."""
    unwrapped = SimpleNamespace(
        cfg=DirectMARLEnvCfg(),
        action_manager=None,
        action_spaces={
            "robot": gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32),
            "object": (
                gym.spaces.Discrete(2)
                if policy_name == "zero"
                else gym.spaces.Box(low=-np.inf, high=np.inf, shape=(1,), dtype=np.float32)
            ),
        },
        device="cpu",
        num_envs=3,
    )
    env = SimpleNamespace(unwrapped=unwrapped, action_space=unwrapped.action_spaces.__getitem__)
    create_policy = create_zero_action_policy if policy_name == "zero" else create_random_action_policy
    policy = create_policy(env)
    actions = policy()

    assert set(actions) == {"robot", "object"}
    assert actions["robot"].shape == (3, 2)
    assert actions["object"].shape == (3, 1)
    if policy_name == "zero":
        assert torch.equal(actions["robot"], torch.zeros(3, 2))
        assert torch.equal(actions["object"], torch.zeros(3, 1, dtype=torch.int64))
    else:
        next_actions = policy()
        for agent in actions:
            for sample in (actions[agent], next_actions[agent]):
                assert sample.shape == actions[agent].shape
                assert sample.dtype == torch.float32
                assert sample.device == torch.device("cpu")
                assert torch.all((sample >= -1) & (sample <= 1))
            assert not torch.equal(actions[agent], next_actions[agent])


def test_simple_agents_parse_device_and_default_to_no_visualizer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Checkpoint-free agents run without a visualizer by default and retain an explicit CLI device."""
    monkeypatch.setattr(sys, "argv", ["pytest"])

    args = simple_agents._parse_args([], "zero")

    assert args.device is None
    assert "visualizer" not in vars(args)
    assert not any(arg.startswith("visualizer=") for arg in sys.argv)

    args = simple_agents._parse_args(["--device", "cuda:1"], "random")

    assert args.device == "cuda:1"


@pytest.mark.parametrize(("cli_device", "policy"), [(None, "zero"), ("cuda:1", "random")])
def test_simple_agents_leave_the_device_to_the_launch(
    cli_device: str | None,
    policy: simple_agents.PolicyName,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checkpoint-free agents pass the CLI device, or None to keep the task's, to the launch that resolves it."""

    class _ExpectedStop(Exception):
        pass

    class _Cfg:
        scene = SimpleNamespace(num_envs=1)
        sim = SimpleNamespace(device="cpu", use_fabric=True)

        def validate(self) -> None:
            pass

    args = SimpleNamespace(
        num_envs=None,
        device=cli_device,
        disable_fabric=False,
        task="Cpu-Task",
    )

    def launch_simulation(cfg, launcher_args):
        assert cfg.sim.device == "cpu"
        assert launcher_args.device == cli_device
        raise _ExpectedStop

    monkeypatch.setattr(simple_agents, "_parse_args", lambda argv, policy: args)
    monkeypatch.setattr(simple_agents, "resolve_task_config", lambda task, agent: (_Cfg(), None))
    monkeypatch.setattr(simple_agents, "launch_simulation", launch_simulation)

    with pytest.raises(_ExpectedStop):
        simple_agents.run([], policy=policy)


def test_zero_agent_rejects_invalid_config_before_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unsupported task presets fail cleanly before a simulator backend is initialized."""

    class _InvalidCfg:
        scene = SimpleNamespace(num_envs=1)
        sim = SimpleNamespace(device="cpu", use_fabric=True)

        def validate(self) -> None:
            raise ValueError("unsupported physics backend")

    args = SimpleNamespace(num_envs=None, device=None, disable_fabric=False, task="Invalid-Task")
    monkeypatch.setattr(simple_agents, "_parse_args", lambda argv, policy: args)
    monkeypatch.setattr(simple_agents, "resolve_task_config", lambda task, agent: (_InvalidCfg(), None))
    monkeypatch.setattr(
        simple_agents,
        "launch_simulation",
        lambda *args, **kwargs: pytest.fail("simulation launched before config validation"),
    )

    with pytest.raises(SystemExit, match="Invalid environment configuration: unsupported physics backend"):
        simple_agents.run([], policy="zero")


@pytest.mark.parametrize("interrupted_operation", ["reset", "step"])
def test_random_agent_closes_environment_after_keyboard_interrupt(monkeypatch, interrupted_operation) -> None:
    """An interrupt during setup or playback closes the environment."""
    close_handlers = []
    previous_handler = signal.getsignal(signal.SIGINT)

    def close():
        close_handlers.append(signal.getsignal(signal.SIGINT))

    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=1),
        sim=SimpleNamespace(device="cpu", use_fabric=True),
        validate=lambda: None,
    )
    env = SimpleNamespace(
        observation_space="observations",
        action_space=SimpleNamespace(shape=(1, 1)),
        unwrapped=SimpleNamespace(
            sim=SimpleNamespace(is_running=lambda: True),
            device="cpu",
        ),
        reset=mock.Mock(),
        step=mock.Mock(),
        close=close,
    )
    getattr(env, interrupted_operation).side_effect = KeyboardInterrupt
    args = SimpleNamespace(max_steps=None, task="Example", device=None, num_envs=None)
    monkeypatch.setattr(simple_agents, "_parse_args", lambda argv, policy: args)
    monkeypatch.setattr(simple_agents, "resolve_task_config", lambda task, agent: (cfg, None))
    monkeypatch.setattr(simple_agents, "launch_simulation", lambda cfg, launcher_args: contextlib.nullcontext())
    monkeypatch.setattr(simple_agents.gym, "make", lambda task, cfg: env)
    monkeypatch.setattr(simple_agents, "create_random_action_policy", lambda environment: lambda: None)

    with pytest.raises(KeyboardInterrupt):
        simple_agents.run([], policy="random")

    assert close_handlers == [signal.SIG_DFL]
    assert signal.getsignal(signal.SIGINT) is previous_handler


@pytest.mark.parametrize(
    ("video_length", "max_steps", "expected_steps"),
    [(None, None, 55), (None, 40, 40)],
    ids=["last_recorder_clip", "max_steps_caps_clip"],
)
def test_simple_agent_video_step_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    video_length: int | None,
    max_steps: int | None,
    expected_steps: int,
) -> None:
    """``--video`` steps until the last recorder's first clip ends (25 + 30), capped by ``--max_steps``."""
    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    recorders = [
        VideoRecorderCfg(output_dir=str(tmp_path), video_length=20),
        VideoRecorderCfg(output_dir=str(tmp_path), video_length=30, step_offset=25),
    ]
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=1),
        sim=SimpleNamespace(device="cpu", use_fabric=True),
        video_recorders=recorders,
        validate=lambda: [recorder.validate() for recorder in recorders],
    )
    env = SimpleNamespace(
        observation_space="observations",
        action_space=SimpleNamespace(shape=(1, 1)),
        unwrapped=SimpleNamespace(
            sim=SimpleNamespace(is_running=lambda: True),
            device="cpu",
        ),
        reset=lambda: None,
        step=mock.Mock(),
        close=mock.Mock(),
    )
    args = SimpleNamespace(
        max_steps=max_steps,
        task="Example",
        device=None,
        num_envs=None,
        video=True,
        video_length=video_length,
        video_interval=None,
    )
    monkeypatch.setattr(common, "check_video_extra_installed", lambda: None)  # moviepy is optional
    launched = mock.Mock(return_value=contextlib.nullcontext())
    monkeypatch.setattr(simple_agents, "_parse_args", lambda argv, policy: args)
    monkeypatch.setattr(simple_agents, "resolve_task_config", lambda task, agent: (cfg, None))
    monkeypatch.setattr(simple_agents, "launch_simulation", launched)
    monkeypatch.setattr(simple_agents.gym, "make", lambda task, cfg: env)
    monkeypatch.setattr(simple_agents, "create_random_action_policy", lambda environment: lambda: None)

    simple_agents.run([], policy="random")
    assert env.step.call_count == expected_steps


def test_simple_agent_request_forwards_video(monkeypatch) -> None:
    """Checkpoint-free requests forward the video flag to the agent CLI."""
    received: list[str] = []
    monkeypatch.setattr(api, "run_zero_agent_cli", lambda argv: received.extend(argv) or 0)

    api.zero_agent(SimpleAgentRequest(task="Isaac-Task", max_steps=5, video=True))

    assert received == ["--task", "Isaac-Task", "--max_steps", "5", "--video"]


def test_train_request_adapts_typed_parameters_to_cli(monkeypatch) -> None:
    """Training requests use typed parameters rather than parser namespaces."""
    received: list[str] = []

    def fake_run_train_cli(argv: list[str]) -> int:
        received.extend(argv)
        return 7

    monkeypatch.setattr(api, "run_train_cli", fake_run_train_cli)

    result = api.train(
        TrainingRequest(
            backend="rsl_rl",
            task="Isaac-Cartpole",
            checkpoint="latest",
            num_envs=32,
            max_iterations=10,
            distributed=True,
            hydra_args=("physics=newton_mjwarp",),
        )
    )

    assert result == 7
    assert received == [
        "--rl_library",
        "rsl_rl",
        "--task",
        "Isaac-Cartpole",
        "--checkpoint",
        "latest",
        "--num_envs",
        "32",
        "--max_iterations",
        "10",
        "--distributed",
        "physics=newton_mjwarp",
    ]


def test_rlinf_parser_uses_unified_checkpoint_and_iteration_flags() -> None:
    """RLinf accepts the public checkpoint and iteration option names."""
    args = train_rlinf._parse_args(["--config_name", "ppo", "--checkpoint", "latest", "--max_iterations", "10"])

    assert args.checkpoint == "latest"
    assert args.max_iterations == 10


@pytest.mark.parametrize("backend", [train_rlinf, play_rlinf], ids=["train", "play"])
def test_rlinf_parser_accepts_env_overrides_between_flags(backend) -> None:
    """Trailing KEY=VALUE env overrides may be mixed with the RLinf options."""
    args = backend._parse_args(["--config_name", "ppo", "physics=newton_mjwarp", "--seed", "1", "a.b=2"])

    assert args.env_overrides == ["physics=newton_mjwarp", "a.b=2"]
    assert args.seed == 1


def test_torchrl_parser_accepts_run_name(monkeypatch) -> None:
    """TorchRL accepts the same run-name option exposed by the other training frontends."""
    from isaaclab_rl.entrypoints.backends import train_torchrl

    monkeypatch.setattr(sys, "argv", ["pytest"])
    args = train_torchrl._parse_args(["--task", "Isaac-Cartpole", "--run_name", "named-run"])

    assert args.run_name == "named-run"


def test_rlinf_rejects_pretrained_checkpoint() -> None:
    """RLinf has no published pre-trained checkpoint."""
    from isaaclab_rl.entrypoints.backends.cli_args_rlinf import resolve_rlinf_checkpoint

    with pytest.raises(ValueError, match="Pre-trained checkpoints are not available for RLinf"):
        resolve_rlinf_checkpoint("pretrained", log_root_path="logs/rlinf", task="Isaac-Task", config_name="ppo")


@pytest.fixture
def rlinf_launch(tmp_path: Path, monkeypatch):
    """Compose real CLI configs with lightweight stand-ins for distributed workers."""
    runner = mock.Mock()
    validate = mock.Mock(side_effect=RuntimeError("worker boundary"))
    modules = {
        "rlinf": {},
        "rlinf.config": {"validate_cfg": validate},
        "rlinf.runners.embodied_runner": {"EmbodiedRunner": mock.Mock(return_value=runner)},
        "rlinf.runners.embodied_eval_runner": {"EmbodiedEvalRunner": mock.Mock()},
        "rlinf.scheduler": {"Cluster": mock.Mock()},
        "rlinf.utils.placement": {"HybridComponentPlacement": mock.Mock()},
        "rlinf.workers.actor.fsdp_actor_worker": {"EmbodiedFSDPActor": mock.Mock()},
        "rlinf.workers.env.env_worker": {"EnvWorker": mock.Mock()},
        "rlinf.workers.rollout.hf.huggingface_worker": {"MultiStepRolloutWorker": mock.Mock()},
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.multiprocessing, "set_start_method", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    for variable in (
        "PYTHONPATH",
        "RLINF_CONFIG_FILE",
        "RLINF_EXT_MODULE",
        "RAY_ENABLE_UV_RUN_RUNTIME_ENV",
        "ISAACLAB_RLINF_TASK",
    ):
        monkeypatch.delenv(variable, raising=False)
    cfg = OmegaConf.create(
        {
            "runner": {"logger": {"log_path": "unused"}, "max_epochs": 1},
            "algorithm": {"loss_type": "actor_critic"},
            "cluster": {},
            "actor": {
                "group_name": "actor",
                "model": {"model_path": "./base", "model_type": "gr00t", "rl_head_config": {"add_value_head": True}},
            },
            "rollout": {
                "group_name": "rollout",
                "model": {"model_path": "./rollout", "rl_head_config": {"disable_dropout": True}},
            },
            "env": {
                "group_name": "env",
                "train": {"total_num_envs": 1, "init_params": {"id": "Test"}},
                "eval": {"init_params": {"id": "Test-Eval"}},
            },
        }
    )

    def launch(backend, *args):
        OmegaConf.save(cfg, tmp_path / "ppo.yaml")
        try:
            backend.run(["--config_path", ".", "--config_name", "ppo", *args])
        finally:
            GlobalHydra.instance().clear()

    return SimpleNamespace(
        cfg=cfg, runner=runner, validate=validate, cluster=sys.modules["rlinf.scheduler"].Cluster, launch=launch
    )


def test_rlinf_launch_passes_checkpoint_and_model_config_to_workers(tmp_path: Path, rlinf_launch) -> None:
    """Real CLI composition supplies the native RLinf weight/resume hooks before workers start.

    The config directory is given relative to the working directory. Training records its run manifest, and
    playback resolves ``latest`` through that manifest although the recipe's eval task id differs from its
    training id.
    """
    validate = rlinf_launch.validate

    def launch(backend, checkpoint: str):
        with pytest.raises(RuntimeError, match="worker boundary"):
            rlinf_launch.launch(backend, "--checkpoint", checkpoint)
        resolved = validate.call_args.args[0]
        assert resolved.actor.model.model_path == str(tmp_path / "base")
        assert resolved.rollout.model.model_path == str(tmp_path / "rollout")
        assert resolved.rollout.model.model_type == "gr00t"
        assert dict(resolved.rollout.model.rl_head_config) == {"add_value_head": True, "disable_dropout": True}
        return resolved

    resume_dir = tmp_path / "previous" / "global_step_400"
    resume_weights = resume_dir / "actor" / "model_state_dict" / "full_weights.pt"
    resume_weights.parent.mkdir(parents=True)
    resume_weights.touch()
    trained = launch(train_rlinf, str(resume_dir.relative_to(tmp_path)))
    assert os.environ["RAY_ENABLE_UV_RUN_RUNTIME_ENV"] == "0"
    assert trained.runner.resume_dir == str(resume_dir)

    # the training launch above created the only manifested run; RLinf saves checkpoints below its run directory
    (run_dir,) = (tmp_path / "logs" / "rlinf").iterdir()
    weights = run_dir / "checkpoints" / "global_step_8" / "actor" / "model_state_dict" / "full_weights.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    played = launch(play_rlinf, "latest")
    assert played.runner.ckpt_path == str(weights)


@pytest.mark.parametrize("backend", [train_rlinf, play_rlinf], ids=["train", "play"])
def test_rlinf_cli_overrides_preserve_split_settings(backend, rlinf_launch) -> None:
    for split in ("train", "eval"):
        rlinf_launch.cfg.env[split].init_params.env_overrides = ["physics=physx", f"env.sim.physics.split={split}"]
    with pytest.raises(RuntimeError, match="worker boundary"):
        rlinf_launch.launch(backend, "--task", "Test-Cosmos", "physics=newton_mjwarp")
    cfg = rlinf_launch.validate.call_args.args[0]
    for split in ("train", "eval"):
        assert cfg.env[split].init_params.id == "Test-Cosmos"
        assert list(cfg.env[split].init_params.env_overrides) == [
            f"env.sim.physics.split={split}",
            "physics=newton_mjwarp",
        ]
    assert os.environ["ISAACLAB_RLINF_TASK"] == "Test-Cosmos"


@pytest.mark.parametrize(
    "backend,training,evaluation,error",
    [
        (train_rlinf, {"gpu_resize_width": 224}, {}, "requires both"),
        (
            play_rlinf,
            {"gpu_resize_width": 224, "gpu_resize_height": 224},
            {"gpu_resize_width": 256},
            "matching train/eval",
        ),
        (train_rlinf, {"gpu_crop_scale": 0.05}, {}, "task observation tensor_processors"),
    ],
)
def test_rlinf_rejects_image_config_before_workers(backend, training, evaluation, error, rlinf_launch) -> None:
    rlinf_launch.cfg.env.train.isaaclab = {"data_config_class": "example:DataConfig", **training}
    rlinf_launch.cfg.env.eval.isaaclab = evaluation
    with pytest.raises(ValueError, match=error):
        rlinf_launch.launch(backend)
    rlinf_launch.validate.assert_not_called()
    rlinf_launch.cluster.assert_not_called()


def _shipped_rlinf_recipes() -> list[str]:
    """Return the names of the RLinf recipes (YAML with ``actor``, ``rollout`` and ``env``) in ``isaaclab_tasks``."""
    root = Path(importlib.util.find_spec("isaaclab_tasks").origin).parent
    recipes = []
    for path in sorted(root.rglob("*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        if isinstance(cfg, dict) and {"actor", "rollout", "env"} <= cfg.keys():
            recipes.append(path.stem)
    return recipes


@pytest.mark.usefixtures("rlinf_launch")
@pytest.mark.parametrize("recipe", _shipped_rlinf_recipes())
def test_rlinf_shipped_recipes_pass_image_validation(recipe: str) -> None:
    """Shipped recipes pass the image checks of the training driver and of every RLinf worker."""
    # isaaclab_contrib is only needed by the RLinf backend
    from isaaclab_contrib.rl.rlinf.config import validate_image_config

    with pytest.raises(RuntimeError, match="worker boundary"):
        try:
            train_rlinf.run(["--config_name", recipe])
        finally:
            GlobalHydra.instance().clear()
    # the extension's register() repeats the check on the raw recipe file, where RLinf only logs failures
    validate_image_config(yaml.safe_load(Path(os.environ["RLINF_CONFIG_FILE"]).read_text()))


@pytest.mark.parametrize("enabled,fail", [(False, False), (True, False), (True, True)])
def test_rlinf_runner_context_lifecycle(enabled, fail, rlinf_launch, monkeypatch) -> None:
    events = []
    runner = rlinf_launch.runner
    rlinf_launch.validate.side_effect = lambda cfg: cfg
    rlinf_launch.cfg.env.train.init_params.env_overrides = ["env.sim.physics.split=train"]
    runner.init_workers.side_effect = lambda: events.append("initialize")

    def train():
        events.append("train")
        if fail:
            raise RuntimeError("training boundary")

    @contextlib.contextmanager
    def context(actual_runner, overrides):
        assert actual_runner is runner
        assert overrides == ["env.sim.physics.split=train"]
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    module = types.ModuleType("_rlinf_context_test")
    module.context = context
    monkeypatch.setitem(sys.modules, module.__name__, module)
    if enabled:
        rlinf_launch.cfg.runner.isaaclab_context = "_rlinf_context_test:context"
    runner.run.side_effect = train
    if fail:
        with pytest.raises(RuntimeError, match="training boundary"):
            rlinf_launch.launch(train_rlinf)
    else:
        rlinf_launch.launch(train_rlinf)
    assert events == (["enter", "initialize", "train", "exit"] if enabled else ["initialize", "train"])


def test_run_backend_restores_sys_argv_after_training(monkeypatch) -> None:
    """A training backend that mutates ``sys.argv`` must not leak the change to the caller."""
    module = types.ModuleType("fake_train_backend")

    def run(argv: list[str]) -> None:
        # backends call set_hydra_args, which overwrites sys.argv while parsing
        sys.argv = [sys.argv[0]] + argv

    module.run = run
    monkeypatch.setitem(sys.modules, module.__name__, module)

    original_argv = list(sys.argv)
    dispatch._run_backend("fake_train_backend", ["physics=newton_mjwarp"])

    assert sys.argv == original_argv


def test_play_request_uses_unified_checkpoint_argument(monkeypatch) -> None:
    """Playback requests map shared fields, including the checkpoint, to CLI arguments."""
    received: list[str] = []

    def fake_run_play_cli(argv: list[str]) -> int:
        received.extend(argv)
        return 0

    monkeypatch.setattr(api, "run_play_cli", fake_run_play_cli)

    api.play(PlaybackRequest(backend="rlinf", task="Isaac-Task", checkpoint="model", video=True))

    assert received == [
        "--rl_library",
        "rlinf",
        "--task",
        "Isaac-Task",
        "--checkpoint",
        "model",
        "--video",
    ]


def test_train_dispatches_selected_backend(monkeypatch) -> None:
    """The unified training dispatcher forwards only backend arguments."""
    received: dict[str, object] = {}

    def _fake_run_backend(module_name: str, argv: list[str]) -> None:
        received.update(module_name=module_name, argv=argv)

    monkeypatch.setattr(dispatch, "_run_backend", _fake_run_backend)

    assert dispatch.run_train_cli(["--rl_library", "rsl_rl", "--task", "Isaac-Cartpole"]) == 0
    assert received == {
        "module_name": "isaaclab_rl.entrypoints.backends.train_rsl_rl",
        "argv": ["--task", "Isaac-Cartpole"],
    }


def test_export_dispatches_selected_backend(monkeypatch) -> None:
    """The unified export dispatcher forwards backend arguments and its status."""
    received: dict[str, object] = {}

    def _fake_run_backend(module_name: str, argv: list[str]) -> int:
        received.update(module_name=module_name, argv=argv)
        return 1

    monkeypatch.setattr(dispatch, "_run_backend", _fake_run_backend)

    assert dispatch.run_export_cli(["--rl_library", "rsl_rl", "--task", "Isaac-Cartpole"]) == 1
    assert received == {
        "module_name": "isaaclab_rl.entrypoints.backends.export_rsl_rl",
        "argv": ["--task", "Isaac-Cartpole"],
    }


def test_dispatch_uses_task_registered_default_backend(monkeypatch) -> None:
    """Direct workers discover downstream tasks before selecting their registered default backend."""
    task_name = "Isaac-DefaultAgentDispatchTest"
    entry_point = SimpleNamespace(
        load=lambda: gym.register(id=task_name, entry_point="dummy:Env", kwargs={"default_agent": "rsl_rl"})
    )
    monkeypatch.setattr(
        cli.importlib.metadata, "entry_points", lambda *, group: [entry_point] if group == "isaaclab.tasks" else []
    )
    monkeypatch.setitem(sys.modules, "isaaclab_tasks", types.ModuleType("isaaclab_tasks"))
    received: dict[str, object] = {}
    monkeypatch.setattr(
        dispatch, "_run_backend", lambda module_name, argv: received.update(module_name=module_name, argv=argv)
    )

    try:
        assert dispatch.run_train_cli(["--task", task_name]) == 0
    finally:
        gym.registry.pop(task_name, None)

    assert received == {"module_name": "isaaclab_rl.entrypoints.backends.train_rsl_rl", "argv": ["--task", task_name]}


def test_dispatch_finds_the_default_backend_of_experimental_tasks() -> None:
    """Tasks of the optional experimental task package also select their registered default backend."""
    pytest.importorskip("isaaclab_tasks_experimental")
    # A fresh process, so that no earlier import has registered the experimental tasks.
    code = (
        "from isaaclab_rl.entrypoints.dispatch import _resolve_default_library\n"
        "print(_resolve_default_library(['--task', 'Isaac-Cartpole-MDP2'], {'rsl_rl': ''}))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip().splitlines()[-1] == "rsl_rl"


def test_dispatch_fuses_option_like_kit_args(monkeypatch) -> None:
    """Space-separated option-like Kit arguments are fused before backend parsing."""
    received: dict[str, object] = {}
    monkeypatch.setattr(dispatch, "_run_backend", lambda module_name, argv: received.update(argv=argv))

    dispatch.run_train_cli(["--rl_library", "rsl_rl", "--kit_args", "--foo=/bar"])

    assert received["argv"] == ["--kit_args=--foo=/bar"]


def test_dispatch_requires_a_backend() -> None:
    """Missing backend selection returns the conventional CLI error status."""
    assert dispatch.run_train_cli([]) == 2


def _torch_backend_state() -> tuple[bool, bool, bool, bool]:
    import torch

    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )


def test_scoped_backend_state_restores_values_after_exception() -> None:
    """Backend-global settings are restored when a scoped operation fails."""
    from isaaclab_rl.entrypoints.common import preserve_attribute, scoped_torch_backend_flags

    original = _torch_backend_state()
    holder = types.SimpleNamespace(value="original")

    with pytest.raises(RuntimeError, match="failed"):
        with (
            scoped_torch_backend_flags(
                cuda_matmul_allow_tf32=False,
                cudnn_allow_tf32=True,
                cudnn_deterministic=True,
                cudnn_benchmark=False,
            ),
            preserve_attribute(holder, "value"),
        ):
            holder.value = "temporary"
            assert _torch_backend_state() == (False, True, True, False)
            raise RuntimeError("failed")

    assert _torch_backend_state() == original
    assert holder.value == "original"


def test_rejected_rsl_training_preserves_torch_backend_state(monkeypatch) -> None:
    """A rejected in-process RSL-RL request does not mutate its caller."""
    import torch

    caller_state = (False, False, True, True)
    settings = (
        (torch.backends.cuda.matmul, "allow_tf32"),
        (torch.backends.cudnn, "allow_tf32"),
        (torch.backends.cudnn, "deterministic"),
        (torch.backends.cudnn, "benchmark"),
    )
    for (target, name), value in zip(settings, caller_state):
        monkeypatch.setattr(target, name, value)

    with pytest.raises(SystemExit):
        dispatch._run_backend("isaaclab_rl.entrypoints.backends.train_rsl_rl", ["--help"])

    assert _torch_backend_state() == caller_state


def test_failed_rsl_training_restores_torch_backend_state(monkeypatch) -> None:
    """RSL-RL training restores its caller's Torch settings after a failure."""
    import torch

    from isaaclab_rl.entrypoints.backends import train_rsl_rl

    caller_state = (False, False, True, False)
    settings = (
        (torch.backends.cuda.matmul, "allow_tf32"),
        (torch.backends.cudnn, "allow_tf32"),
        (torch.backends.cudnn, "deterministic"),
        (torch.backends.cudnn, "benchmark"),
    )
    for (target, name), value in zip(settings, caller_state):
        monkeypatch.setattr(target, name, value)

    monkeypatch.setattr(train_rsl_rl, "_parse_args", lambda argv: types.SimpleNamespace())

    def fail_after_mutation(_args_cli) -> None:
        assert _torch_backend_state() == (True, True, False, True)
        raise RuntimeError("failed")

    monkeypatch.setattr(train_rsl_rl, "_run", fail_after_mutation)
    with pytest.raises(RuntimeError, match="failed"):
        train_rsl_rl.run([])

    assert _torch_backend_state() == caller_state


@pytest.mark.parametrize("mode", ["train", "play"])
def test_rsl_registers_external_task_before_agent_discovery(monkeypatch, mode) -> None:
    """External task registration preserves selector aliases through callback filtering."""
    entrypoint = importlib.import_module(f"isaaclab_rl.entrypoints.backends.{mode}_rsl_rl")
    task_name = "Isaac-ExternalCallbackOrderTest"
    callback_module_name = "_external_callback_order_test"
    callback_module = types.ModuleType(callback_module_name)
    selections = ["--physics", "newton_mjwarp", "--renderer", "newton_warp", "--viz", "newton"]

    def register_task() -> list[str]:
        gym.register(
            id=task_name,
            entry_point="dummy:Env",
            kwargs={"rsl_rl_cfg_entry_point": "dummy:AgentCfg"},
        )
        return selections

    callback_module.register_task = register_task
    monkeypatch.setitem(sys.modules, callback_module_name, callback_module)
    argv = [f"{mode}.py", "--task", task_name]
    argv += ["--external_callback", f"{callback_module_name}.register_task", *selections, "--callback_option=42"]
    if mode == "train":
        argv.append("--no-resume_optimizer_state")
    monkeypatch.setattr(sys, "argv", argv)
    gym.registry.pop(task_name, None)

    try:
        args = entrypoint._parse_args(sys.argv[1:])
    finally:
        gym.registry.pop(task_name, None)

    assert args.task == task_name
    if mode == "train":
        assert not args.resume_optimizer_state
    assert sys.argv[1:] == ["physics=newton_mjwarp", "renderer=newton_warp", "visualizer=newton"]
    assert not {"physics", "renderer", "visualizer"}.intersection(vars(args))


@pytest.mark.parametrize("mode", ["train", "play"])
def test_rsl_task_registration_preserves_remaining_overrides(monkeypatch, mode) -> None:
    """Task-owned registration consumes custom arguments while preserving preset aliases for Hydra."""
    from isaaclab_tasks.utils import task_registration

    entrypoint = importlib.import_module(f"isaaclab_rl.entrypoints.backends.{mode}_rsl_rl")
    task_name = "Isaac-TaskOwnedCallbackOrderTest"
    selections = ["--physics", "newton_mjwarp", "--renderer", "newton_warp", "--viz", "none", "agent.seed=3"]
    argv = ["--task", task_name, "--callback_option=42", *selections]
    observed_argv = []

    def register_task():
        observed_argv.append(sys.argv[1:])
        gym.registry.pop(task_name)
        gym.register(id=task_name, entry_point="dummy:Env", kwargs={"rsl_rl_cfg_entry_point": "dummy:AgentCfg"})
        return selections

    monkeypatch.setattr(task_registration, "load_external_tasks", mock.Mock())
    monkeypatch.setattr(sys, "argv", ["caller.py"])
    gym.register(
        id=task_name,
        entry_point="dummy:Env",
        kwargs={task_registration.TASK_REGISTRATION_CALLBACK_KEY: register_task},
    )
    try:
        args = entrypoint._parse_args(argv)
    finally:
        gym.registry.pop(task_name, None)

    assert args.task == task_name
    assert observed_argv == [argv]
    assert sorted(sys.argv[1:]) == ["agent.seed=3", "physics=newton_mjwarp", "renderer=newton_warp", "visualizer=none"]


def test_skrl_training_restores_jax_backend(monkeypatch) -> None:
    """SKRL training removes the JAX backend setting it created after an exception."""
    skrl = pytest.importorskip("skrl")

    from isaaclab_rl.entrypoints.backends import train_skrl

    monkeypatch.delattr(skrl.config.jax, "backend", raising=False)
    monkeypatch.setattr(train_skrl, "_parse_args", lambda argv: types.SimpleNamespace(ml_framework="jax"))

    def fail_after_mutation(_args_cli) -> None:
        assert skrl.config.jax.backend == "jax"
        skrl.config.jax.backend = "mutated"
        raise RuntimeError("failed")

    monkeypatch.setattr(train_skrl, "_run", fail_after_mutation)
    with pytest.raises(RuntimeError, match="failed"):
        train_skrl.run([])

    assert not hasattr(skrl.config.jax, "backend")


def test_skrl_agent_config_selection_is_explicit() -> None:
    """SKRL uses the canonical task config unless the user explicitly selects another source."""
    from isaaclab_rl.skrl import resolve_skrl_agent_cfg_entry_point as resolve

    assert resolve(None, None) == resolve(None, "PPO") == "skrl_cfg_entry_point"
    assert resolve(None, "AMP") == "skrl_amp_cfg_entry_point"
    assert resolve("skrl_custom_cfg_entry_point", None) == "skrl_custom_cfg_entry_point"
    assert resolve("sac", None) == "skrl_sac_cfg_entry_point"


def test_skrl_algorithm_comes_from_resolved_config() -> None:
    """The resolved agent class, rather than the registry-key spelling, owns algorithm identity."""
    from isaaclab_rl.skrl import resolve_skrl_algorithm

    assert resolve_skrl_algorithm({"agent": {"class": "AMP"}}) == "amp"
    assert resolve_skrl_algorithm({"agent": {"class": "PPO"}}, "PPO") == "ppo"
    with pytest.raises(ValueError, match="does not match the resolved agent.class"):
        resolve_skrl_algorithm({"agent": {"class": "AMP"}}, "PPO")
    with pytest.raises(ValueError, match="must define a non-empty 'agent.class'"):
        resolve_skrl_algorithm({})


def test_skrl_training_parser_leaves_algorithm_implicit(monkeypatch) -> None:
    """The canonical task config decides the algorithm when the CLI omits both selectors."""
    from isaaclab_rl.entrypoints.backends import train_skrl

    monkeypatch.setattr(sys, "argv", ["train_skrl.py"])
    args = train_skrl._parse_args(["--task", "Isaac-Cartpole"])

    assert args.agent is None
    assert args.algorithm is None


@pytest.mark.parametrize("motion", ["Dance", "Run", "Walk"])
def test_humanoid_amp_tasks_register_canonical_skrl_config(motion) -> None:
    """SKRL-only AMP tasks work through the same canonical entry point as other tasks."""
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry

    spec = gym.spec(f"IsaacContrib-Humanoid-AMP-{motion}-Direct")

    assert spec.kwargs["default_agent"] == "skrl"
    assert spec.kwargs["skrl_cfg_entry_point"] == spec.kwargs["skrl_amp_cfg_entry_point"]
    assert load_cfg_from_registry(spec.id, "skrl_cfg_entry_point")["agent"]["class"] == "AMP"


def test_skrl_play_restores_jax_backend(monkeypatch) -> None:
    """SKRL playback removes the JAX backend setting it created after an exception."""
    skrl = pytest.importorskip("skrl")

    from isaaclab_rl.entrypoints.backends import play_skrl

    monkeypatch.setattr(sys, "argv", ["play_skrl.py"])
    args = play_skrl._parse_args(["--task", "Isaac-Cartpole"])
    assert args.agent is None
    assert args.algorithm is None

    monkeypatch.delattr(skrl.config.jax, "backend", raising=False)
    monkeypatch.setattr(play_skrl, "_parse_args", lambda argv: types.SimpleNamespace(ml_framework="jax"))

    def fail_after_mutation(_args_cli) -> None:
        assert skrl.config.jax.backend == "jax"
        skrl.config.jax.backend = "mutated"
        raise RuntimeError("failed")

    monkeypatch.setattr(play_skrl, "_run", fail_after_mutation)
    with pytest.raises(RuntimeError, match="failed"):
        play_skrl.run([])

    assert not hasattr(skrl.config.jax, "backend")


def test_rsl_rl_logger_records_the_iteration_logs_and_images_of_a_logged_env(tmp_path) -> None:
    """The logger records the means that an environment reads out for the iteration instead of its step logs, and its
    images."""
    pytest.importorskip("rsl_rl")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tensordict import TensorDict

    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner

    obs = TensorDict({"obs": torch.ones(1, 2)}, batch_size=[1])

    class LoggedEnv:
        """Step logs of 1, whose mean over the iteration the environment reads out as 5."""

        def read_logs(self) -> dict[str, torch.Tensor]:
            return {"Metrics/value": torch.tensor(5.0)}

        def read_images(self) -> dict[str, torch.Tensor]:
            return {"env/image": torch.full((4, 4, 3), 255, dtype=torch.uint8)}

    env = SimpleNamespace(
        get_observations=lambda: obs,
        step=lambda actions: (obs, torch.zeros(1), torch.zeros(1), {"log": {"Metrics/value": torch.tensor(1.0)}}),
        num_envs=1,
        num_actions=1,
        device="cpu",
        cfg={},
        unwrapped=LoggedEnv(),
    )
    cfg = {
        "num_steps_per_env": 2,
        "save_interval": 10,
        "obs_groups": {"actor": ["obs"], "critic": ["obs"]},
        "algorithm": {"class_name": "PPO", "num_mini_batches": 1},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [4],
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [4]},
    }
    agent_cfg = SimpleNamespace(**cfg, class_name="rsl_rl.runners:OnPolicyRunner", device="cpu")
    runner = create_rsl_rl_runner(env, agent_cfg, log_dir=str(tmp_path))
    runner.learn(num_learning_iterations=1)
    runner.logger.writer.flush()

    events = EventAccumulator(str(tmp_path))
    events.Reload()
    assert [event.value for event in events.Scalars("Metrics/value")] == [5.0]
    assert events.Tags()["images"] == ["env/image"]


@pytest.mark.parametrize("resume_optimizer_state", [False, True])
@pytest.mark.parametrize("runner_class", ["OnPolicyRunner", "DistillationRunner"])
def test_rsl_rl_checkpoint_preserves_selected_optimizer_state(
    tmp_path, resume_optimizer_state: bool, runner_class: str
) -> None:
    """Runner continuation restores models, iteration, RND, and the environment's training progress while optionally
    resetting the policy optimizer."""
    pytest.importorskip("rsl_rl")
    from tensordict import TensorDict

    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, rsl_rl_load_cfg

    distillation = runner_class == "DistillationRunner"
    model_names = ("student", "teacher") if distillation else ("actor", "critic")
    obs = TensorDict({"obs": torch.ones(1, 2)}, batch_size=[1])

    class ProgressEnv:
        """Training progress that checkpoints keep, as the curricula of an MDP2 environment."""

        step_dt = 0.01

        def __init__(self, level: float):
            self.level = torch.tensor([level])

        def checkpoint(self) -> dict[str, torch.Tensor]:
            return {"level": self.level.clone()}

        def restore(self, saved: dict[str, torch.Tensor]) -> None:
            self.level.copy_(saved["level"])

    def make_runner(learning_rate, level):
        unwrapped = ProgressEnv(level)
        env = SimpleNamespace(get_observations=lambda: obs, num_envs=1, num_actions=1, cfg={}, unwrapped=unwrapped)
        cfg = {
            "num_steps_per_env": 15,
            "obs_groups": {name: ["obs"] for name in (*model_names, "rnd_state")},
            "algorithm": {"class_name": "Distillation" if distillation else "PPO", "learning_rate": learning_rate},
            **{name: {"class_name": "MLPModel", "hidden_dims": [4]} for name in model_names},
        }
        if not distillation:
            cfg["actor"]["distribution_cfg"] = {"class_name": "GaussianDistribution", "init_std": 1.0}
            cfg["algorithm"]["rnd_cfg"] = {
                "num_outputs": 2,
                "predictor_hidden_dims": [4],
                "target_hidden_dims": [4],
                "weight": 1.0,
                "learning_rate": learning_rate,
            }
        agent_cfg = SimpleNamespace(**cfg, class_name=f"rsl_rl.runners:{runner_class}", device="cpu")
        return create_rsl_rl_runner(env, agent_cfg)

    source = make_runner(3e-4, 3.0)
    source.alg.get_policy()(obs).sum().backward()
    source.alg.optimizer.step()
    if not distillation:
        source.alg.rnd.predictor(obs["obs"]).sum().backward()
        source.alg.rnd.optimizer.step()
    source.current_learning_iteration = 17
    checkpoint = str(tmp_path / "model.pt")
    source.save(checkpoint)
    destination = make_runner(1e-5, 0.0)
    destination.load(checkpoint, load_cfg=rsl_rl_load_cfg(destination, resume_optimizer_state))

    assert destination.current_learning_iteration == source.current_learning_iteration
    assert destination.env.unwrapped.level.item() == 3.0
    if distillation:
        assert destination.alg.teacher_loaded
    source_state, destination_state = source.alg.save(), destination.alg.save()
    for key in source_state:
        if key != "optimizer_state_dict":
            torch.testing.assert_close(destination_state[key], source_state[key])
    assert destination.alg.optimizer.param_groups[0]["lr"] == (3e-4 if resume_optimizer_state else 1e-5)
    if not resume_optimizer_state:
        assert not destination.alg.optimizer.state
    else:
        torch.testing.assert_close(destination_state["optimizer_state_dict"], source_state["optimizer_state_dict"])


@pytest.mark.parametrize(
    ("entry", "num_actions"),
    [
        ("isaaclab_tasks.contrib.keyboard.agents.rsl_rl_ppo_cfg:SO101PPORunnerCfg", 6),
        ("isaaclab_tasks.contrib.multitask_manipulation.agents.rsl_rl_ppo_cfg:MultitaskManipulationPPORunnerCfg", 22),
        ("isaaclab_tasks.core.lift.config.kuka_allegro.agents.rsl_rl_ppo_cfg:KukaAllegroSingleCameraPPORunnerCfg", 16),
    ],
)
def test_custom_rsl_models_construct_from_serialized_configs(entry: str, num_actions: int) -> None:
    """Model-specific options do not leak into existing custom constructor signatures."""
    from rsl_rl.utils import resolve_callable
    from tensordict import TensorDict

    cfg = resolve_callable(entry)().to_dict()
    assert "network_cfg" not in cfg["actor"] and "network_cfg" not in cfg["critic"]
    obs = TensorDict(
        {
            "policy": torch.randn(4, 30),
            "proprio": torch.randn(4, 12),
            "perception": torch.randn(4, 5),
            "base_image": torch.zeros(4, 3, 64, 64, dtype=torch.uint8),
        },
        batch_size=[4],
    )
    obs["policy"][:, :3] = torch.nn.functional.one_hot(torch.arange(4) % 3, 3).float()
    cfg["multi_gpu"] = None
    algorithm = resolve_callable(cfg["algorithm"]["class_name"]).construct_algorithm(
        obs, SimpleNamespace(num_envs=4, num_actions=num_actions), cfg, "cpu"
    )
    assert algorithm.actor(obs).shape == (4, num_actions)
    assert torch.isfinite(algorithm.critic(obs)).all()


def test_sac_configuration_tracks_native_constructor() -> None:
    """Typed SAC options track the constructor while retaining the task learning rates."""
    import inspect
    from dataclasses import MISSING, fields

    from rsl_rl.algorithms import SAC

    from isaaclab_rl.rsl_rl import RslRlSacAlgorithmCfg

    cfg = RslRlSacAlgorithmCfg()
    parameters = inspect.signature(SAC.__init__).parameters
    injected = {"self", "actor", "critics", "storage", "device", "multi_gpu_cfg"}
    construction = {"class_name", "num_critics", "replay_buffer_capacity", "max_replay_memory_fraction"}
    assert {field.name for field in fields(cfg)} - construction == set(parameters) - injected
    for name, parameter in parameters.items():
        if name not in injected and not isinstance(getattr(cfg, name), type(MISSING)):
            expected = (
                1e-4
                if name in {"actor_learning_rate", "critic_learning_rate", "alpha_learning_rate"}
                else parameter.default
            )
            assert getattr(cfg, name) == expected, name


@pytest.mark.parametrize(
    ("workflow", "explicit_callback"),
    [
        (["train", "--rl_library", "rsl_rl"], False),
        (["play", "--rl_library", "rsl_rl"], True),
    ],
    ids=["train", "play"],
)
def test_workflow_registers_task_before_preset_help(tmp_path, workflow, explicit_callback):
    """Task help must see the config supplied by registration, including explicit overrides."""
    (tmp_path / "registration_plugin.py").write_text(
        """
import argparse
import sys
import gymnasium as gym

task = "Isaac-WorkflowRegistration-Test"

def environment_config():
    return {}

def register_task():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--callback_option")
    args, remaining = parser.parse_known_args()
    assert args.callback_option == "example"
    gym.registry.pop(task, None)
    gym.register(task, entry_point="unused:Env", kwargs={"env_cfg_entry_point": environment_config})
    print("WORKFLOW_TASK_REGISTERED", flush=True)
    return remaining

if "--external_callback" not in sys.argv:
    gym.register(task, entry_point="unused:Env", kwargs={"task_registration_callback": register_task})
""",
        encoding="utf-8",
    )
    dist_info = tmp_path / "registration_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: registration-plugin\nVersion: 0.1\n", encoding="utf-8")
    (dist_info / "entry_points.txt").write_text(
        "[isaaclab.tasks]\nregistration_test = registration_plugin\n", encoding="utf-8"
    )
    args = [*workflow, "--task", "Isaac-WorkflowRegistration-Test", "--callback_option", "example", "--help"]
    if explicit_callback:
        args.extend(["--external_callback", "registration_plugin.register_task"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", *args], env=env, capture_output=True, text=True, check=False, timeout=120
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("WORKFLOW_TASK_REGISTERED") == 1
    assert "preset selection:" in result.stdout
    assert "Available: (none)" in " ".join(result.stdout.split())
