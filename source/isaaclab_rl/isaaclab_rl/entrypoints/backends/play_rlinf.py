# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RLinf evaluation backend of the unified reinforcement learning entrypoint.

Evaluation uses RLinf's Ray-based worker infrastructure, including on a single GPU.

Usage:
    # Evaluate a trained checkpoint (config YAML discovered in the isaaclab_tasks package)
    uv run isaaclab play --rl_library rlinf --config_name isaaclab_ppo_gr00t_assemble_trocar \\
        --model_path /path/to/checkpoint

    # Evaluate with a config YAML in a custom directory
    uv run isaaclab play --rl_library rlinf --config_path /path/to/config/dir \\
        --config_name isaaclab_ppo_gr00t_assemble_trocar --model_path /path/to/checkpoint

    # Evaluate with video recording
    uv run isaaclab play --rl_library rlinf --config_name isaaclab_ppo_gr00t_assemble_trocar \\
        --model_path /path/to/checkpoint --video
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

from isaaclab_tasks.utils import setup_preset_cli

from . import cli_args_rlinf as cli_args

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse RLinf evaluation arguments."""
    parser = argparse.ArgumentParser(description="Evaluate a trained RLinf agent.")
    cli_args.add_rlinf_args(parser)
    parser.add_argument(
        "--teleop", action=argparse.BooleanOptionalAction, default=None, help="Enable task-configured teleoperation."
    )
    parser.add_argument(
        "--num_episodes", type=int, default=None, help="Number of evaluation episodes (overrides the config if set)."
    )
    parser.add_argument(
        "--video",
        action="store_true",
        default=False,
        help="Save the evaluation videos RLinf records (its env.eval.video_cfg); takes no source.",
    )
    args_cli, env_overrides = setup_preset_cli(parser, argv)
    args_cli.env_overrides = env_overrides
    if args_cli.teleop is True:
        parser.error("RLinf runs environments in remote workers and cannot use local teleoperation; use --no-teleop")
    if not args_cli.config_name:
        parser.error("--config_name is required (e.g. --config_name isaaclab_ppo_gr00t_assemble_trocar)")
    return args_cli


def run(argv: list[str]) -> None:
    """Launch RLinf evaluation."""
    args_cli = _parse_args(argv)
    config_name = args_cli.config_name
    config_dir = cli_args.configure_rlinf_environment(config_name, args_cli.config_path, args_cli.task)

    # rlinf reads RLINF_EXT_MODULE and RLINF_CONFIG_FILE at import time, so it is imported after the setup above
    import rlinf  # noqa: F401
    import torch.multiprocessing as mp
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf, open_dict
    from rlinf.config import validate_cfg
    from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    from isaaclab_contrib.rl.rlinf.config import validate_image_config

    mp.set_start_method("spawn", force=True)

    logger.info(f"Using config: {config_name}")
    logger.info(f"Config path: {config_dir}")
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=config_dir)
    cfg = compose(config_name=config_name)

    task_id = args_cli.task or cfg.env.eval.init_params.id
    if args_cli.teleop is not False:
        import gymnasium as gym

        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils import resolve_task_config

        task_spec = gym.registry.get(task_id.split(":")[-1])
        if task_spec is not None and "env_cfg_entry_point" in task_spec.kwargs:
            env_cfg, _ = resolve_task_config(task_id, "", play_mode=True, overrides=[])
            from ..common import has_play_teleop

            if has_play_teleop(env_cfg):
                raise ValueError(
                    "RLinf runs environments in remote workers and cannot activate task teleop action terms; "
                    "use --no-teleop"
                )
    logger.info(f"Task: {task_id}")
    # hyphens instead of colons in the time stamp; colons are invalid in Windows paths
    timestamp = datetime.now().strftime("%Y%m%d-%H-%M-%S")
    log_dir = Path("logs") / "rlinf" / "eval" / f"{timestamp}-{task_id.replace('/', '_')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Logging to: {log_dir}")

    with open_dict(cfg):
        cfg.runner.only_eval = True
        cfg.runner.logger.log_path = str(log_dir)
        if args_cli.model_path:
            cfg.rollout.model.model_path = args_cli.model_path
        if args_cli.checkpoint:
            # training runs record env.train.init_params.id in their manifests, which may differ from the eval id
            cfg.runner.ckpt_path = cli_args.resolve_rlinf_checkpoint(
                args_cli.checkpoint,
                log_root_path=str(Path("logs") / "rlinf"),
                task=args_cli.task or cfg.env.train.init_params.id,
                config_name=config_name,
            )
        if args_cli.video:
            cfg.env.eval.video_cfg.save_video = True
            cfg.env.eval.video_cfg.video_base_dir = str(log_dir / "videos")
        if args_cli.task:
            cfg.env.eval.init_params.id = args_cli.task
            cfg.env.train.init_params.id = args_cli.task
        if args_cli.num_envs is not None:
            cfg.env.eval.total_num_envs = args_cli.num_envs
        if args_cli.seed is not None:
            cfg.actor.seed = args_cli.seed
        if args_cli.num_episodes is not None:
            cfg.algorithm.eval_rollout_epoch = args_cli.num_episodes
        for split in ("train", "eval"):
            configured = list(cfg.env[split].init_params.get("env_overrides") or ())
            cfg.env[split].init_params.env_overrides = cli_args.merge_env_overrides(configured, args_cli.env_overrides)
        cfg.rollout.model = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
        # Ray workers may launch from a different working directory.
        for model in (cfg.actor.model, cfg.rollout.model):
            model.model_path = str(Path(model.model_path).expanduser().resolve())

    validate_image_config(cfg)
    cfg = validate_cfg(cfg)
    fields = {
        "Task": cfg.env.eval.init_params.id,
        "Num envs": cfg.env.eval.total_num_envs,
        "Model": cfg.rollout.model.model_path,
        "Checkpoint": cfg.runner.get("ckpt_path"),
        "Videos": cfg.env.eval.video_cfg.save_video,
        "Env overrides": list(args_cli.env_overrides),
    }
    if cfg.env.eval.video_cfg.save_video:
        fields["Video dir"] = cfg.env.eval.video_cfg.video_base_dir
    fields["Log dir"] = log_dir
    cli_args.print_rlinf_banner("RLinf Evaluation Configuration", fields)

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)
    rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=component_placement.get_strategy("rollout")
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=component_placement.get_strategy("env")
    )

    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout_group, env=env_group)
    runner.init_workers()
    logger.info("Policy playback is running, press Ctrl+C to exit...")
    runner.run()
