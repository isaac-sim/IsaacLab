# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RLinf training backend of the unified reinforcement learning entrypoint."""

from __future__ import annotations

import argparse
import logging
import os
import re
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from isaaclab_tasks.utils import setup_preset_cli

from ..common import write_run_manifest
from . import cli_args_rlinf as cli_args

logger = logging.getLogger(__name__)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse RLinf training arguments."""
    parser = argparse.ArgumentParser(description="Train an RL agent with RLinf.")
    cli_args.add_rlinf_args(parser)
    parser.add_argument("--max_iterations", type=int, default=None, help="RL policy training iterations.")
    parser.add_argument("--list_tasks", action="store_true", default=False, help="List all available tasks and exit.")
    args_cli, env_overrides = setup_preset_cli(parser, argv)
    args_cli.env_overrides = env_overrides
    if not args_cli.list_tasks and not args_cli.config_name:
        parser.error("--config_name is required (e.g. --config_name isaaclab_ppo_gr00t_assemble_trocar)")
    return args_cli


def _list_tasks() -> None:
    """List the tasks registered with RLinf."""
    rule = "=" * 60
    print(f"\n{rule}\nAvailable RLinf Tasks\n{rule}\n\n[RLinf Registered Tasks]")
    try:
        # rlinf reads RLINF_EXT_MODULE at import time and is only needed for the listing
        from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS
    except ImportError:
        print("  (Could not import RLinf registry)")
    else:
        for task_id in sorted(REGISTER_ISAACLAB_ENVS):
            print(f"  - {task_id}")
    print(f"\n{rule}")


def run(argv: list[str]) -> None:
    """Launch RLinf training."""
    # required for RLinf to register Isaac Lab tasks and converters
    os.environ.setdefault("RLINF_EXT_MODULE", "isaaclab_contrib.rl.rlinf.extension")
    args_cli = _parse_args(argv)
    if args_cli.list_tasks:
        _list_tasks()
        return

    config_name = args_cli.config_name
    config_dir = cli_args.configure_rlinf_environment(config_name, args_cli.config_path, args_cli.task)

    # rlinf reads RLINF_EXT_MODULE and RLINF_CONFIG_FILE at import time, so it is imported after the setup above
    import rlinf  # noqa: F401
    import torch.multiprocessing as mp
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf, open_dict
    from rlinf.config import validate_cfg
    from rlinf.runners.embodied_runner import EmbodiedRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

    from isaaclab.utils.string import string_to_callable

    from isaaclab_contrib.rl.rlinf.config import validate_image_config

    mp.set_start_method("spawn", force=True)

    logger.info(f"Using config: {config_name}")
    logger.info(f"Config path: {config_dir}")
    GlobalHydra.instance().clear()
    initialize_config_dir(config_dir=config_dir)
    cfg = compose(config_name=config_name)

    task_id = args_cli.task or cfg.env.train.init_params.id
    logger.info(f"Task: {task_id}")
    # hyphens instead of colons in the time stamp; colons are invalid in Windows paths
    timestamp = datetime.now().strftime("%Y%m%d-%H-%M-%S")
    log_dir = Path("logs") / "rlinf" / f"{timestamp}-{task_id.replace('/', '_')}"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Logging to: {log_dir}")

    with open_dict(cfg):
        cfg.runner.logger.log_path = str(log_dir)
        if args_cli.task:
            cfg.env.train.init_params.id = args_cli.task
            cfg.env.eval.init_params.id = args_cli.task
        if args_cli.num_envs is not None:
            cfg.env.train.total_num_envs = args_cli.num_envs
            cfg.env.eval.total_num_envs = args_cli.num_envs
        if args_cli.seed is not None:
            cfg.actor.seed = args_cli.seed
        if args_cli.max_iterations is not None:
            cfg.runner.max_epochs = args_cli.max_iterations
        if args_cli.model_path is not None:
            cfg.actor.model.model_path = args_cli.model_path
            cfg.rollout.model.model_path = args_cli.model_path
        if args_cli.only_eval:
            cfg.runner.only_eval = True
        for split in ("train", "eval"):
            configured = list(cfg.env[split].init_params.get("env_overrides") or ())
            cfg.env[split].init_params.env_overrides = cli_args.merge_env_overrides(configured, args_cli.env_overrides)
        if args_cli.checkpoint:
            checkpoint_path = cli_args.resolve_rlinf_checkpoint(
                args_cli.checkpoint,
                log_root_path=str(Path("logs") / "rlinf"),
                task=task_id,
                config_name=config_name,
            )
            for directory in Path(checkpoint_path).parents:
                if re.fullmatch(r"global_step_\d+", directory.name):
                    cfg.runner.resume_dir = str(directory)
                    break
            else:
                raise ValueError(f"Cannot resume: {checkpoint_path} is not inside a global_step_<N> directory.")
        cfg.rollout.model = OmegaConf.merge(cfg.actor.model, cfg.rollout.model)
        # Ray workers may launch from a different working directory.
        for model in (cfg.actor.model, cfg.rollout.model):
            model.model_path = str(Path(model.model_path).expanduser().resolve())

    # Match the saved optimizer layout before DCP loading: post-warmup checkpoints
    # contain actor and critic groups, while warmup initializes only the critic group.
    if (
        cfg.runner.get("resume_dir")
        and cfg.actor.get("training_backend") == "fsdp"
        and cfg.algorithm.get("loss_type") == "actor_critic"
        and cfg.actor.model.get("add_value_head", False)
        and (cfg.actor.get("optim", {}).get("critic_warmup_steps") or 0) > 0
    ):
        from torch.distributed.checkpoint import FileSystemReader

        checkpoint_dir = Path(cfg.runner.resume_dir).expanduser().resolve() / "actor" / "dcp_checkpoint"
        if not checkpoint_dir.is_dir():
            checkpoint_dir = checkpoint_dir.parent
        metadata = FileSystemReader(checkpoint_dir).read_metadata()
        prefix = "fsdp_checkpoint.optimizers.param_groups."
        groups = {key[len(prefix) :].split(".", 1)[0] for key in metadata.state_dict_metadata if key.startswith(prefix)}
        if groups != {"0", "1"}:
            raise ValueError(
                f"Cannot safely resume critic warmup from '{checkpoint_dir}': expected actor and critic groups. "
                "RLinf does not save critic warmup progress; use a checkpoint saved after warmup has finished."
            )
        cfg.actor.optim.critic_warmup_steps = 0

    write_run_manifest(str(log_dir), library="rlinf", task=task_id, metadata={"config_name": config_name})
    validate_image_config(cfg)
    cfg = validate_cfg(cfg)
    cli_args.print_rlinf_banner(
        "RLinf Training Configuration",
        {
            "Task": cfg.env.train.init_params.id,
            "Num envs": cfg.env.train.total_num_envs,
            "Max iterations": cfg.runner.max_epochs,
            "Model": cfg.actor.model.model_path,
            "Algorithm": cfg.algorithm.loss_type,
            "Env overrides": list(args_cli.env_overrides),
            "Log dir": log_dir,
        },
    )

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)

    if cfg.algorithm.loss_type == "embodied_sac":
        from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy

        actor_worker_cls = EmbodiedSACFSDPPolicy
    else:
        from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor

        actor_worker_cls = EmbodiedFSDPActor
    actor_group = actor_worker_cls.create_group(cfg).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=component_placement.get_strategy("actor")
    )
    rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=component_placement.get_strategy("rollout")
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=component_placement.get_strategy("env")
    )

    runner = EmbodiedRunner(cfg=cfg, actor=actor_group, rollout=rollout_group, env=env_group)
    context = nullcontext()
    if entry_point := cfg.runner.get("isaaclab_context"):
        context = string_to_callable(entry_point)(runner, list(cfg.env.train.init_params.env_overrides))
    with context:
        runner.init_workers()
        runner.run()
