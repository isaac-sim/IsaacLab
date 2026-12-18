# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""RLinf extension module for IsaacLab tasks.

This module is loaded by RLinf's Worker._load_user_extensions() when
RLINF_EXT_MODULE=isaaclab_contrib.rl.rlinf.extension is set in the environment.

It registers IsaacLab tasks into RLinf's registries, allowing IsaacLab users
to train on their tasks without modifying RLinf source code.

Configuration is read from the Hydra YAML config under `env.train.isaaclab`:
    env:
      train:
        isaaclab: &isaaclab_config  # YAML anchor for reuse
          task_description: "..."
          main_images: "front_camera"
          success_observation: {group: "metrics", key: "success"}
          extra_view_images: ["left_wrist_camera", "right_wrist_camera"]
          states:
            - key: "robot_joint_state"
              slice: [15, 29]
          gr00t_mapping:
            video:
              main_images: "video.room_view"
              ...
          action_mapping:
            prefix_pad: 15
      eval:
        isaaclab: *isaaclab_config  # Reuse via YAML anchor

The CLI's ``--task`` selects the task ID for all workers. Otherwise the extension uses
``env.train.init_params.id`` and ``env.eval.init_params.id`` from the YAML config.

Usage:
    export RLINF_EXT_MODULE=isaaclab_contrib.rl.rlinf.extension
    export RLINF_CONFIG_FILE=/path/to/isaaclab_ppo_gr00t_assemble_trocar.yaml
"""

from __future__ import annotations

import collections.abc
import contextlib
import logging
import os
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import gymnasium as gym
import numpy as np
import torch
import yaml
from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv
from rlinf.models.embodiment.gr00t import embodiment_tags

import isaaclab.app
import isaaclab.cli
from isaaclab.utils.images import resize_images

from .config import validate_image_config

if TYPE_CHECKING:
    import torch

    from isaaclab.envs import ManagerBasedRLEnv, VecEnvStepReturn

logger = logging.getLogger(__name__)

_registered = False

# Cache for YAML config (loaded once per process)
_full_cfg_cache: dict | None = None


def register() -> None:
    """Register IsaacLab extensions into RLinf.

    This function is called automatically by RLinf's Worker._load_user_extensions()
    when RLINF_EXT_MODULE=isaaclab_contrib.rl.rlinf.extension is set.

    It performs the following registrations:
    1. Registers GR00T obs/action converters
    2. Registers GR00T data config
    3. Patches GR00T get_model for custom embodiment
    4. Registers task IDs from YAML config (env.*.init_params.id) into REGISTER_ISAACLAB_ENVS
    """
    global _registered
    if _registered:
        return
    _registered = True

    logger.info("isaaclab_contrib.rl.rlinf.extension: Registering IsaacLab extensions...")

    # Load config once and pass to all registration functions
    cfg = _get_isaaclab_cfg()

    _register_gr00t_converters(cfg)
    _patch_gr00t_get_model(cfg)
    _register_isaaclab_envs()

    logger.info("isaaclab_contrib.rl.rlinf.extension: Registration complete.")


def _load_full_cfg() -> dict:
    """Load and cache the full YAML config from ``RLINF_CONFIG_FILE``.

    Raises:
        ValueError: If the ``RLINF_CONFIG_FILE`` environment variable is not set.

    Returns:
        The parsed YAML config as a nested dictionary.
    """
    global _full_cfg_cache
    if _full_cfg_cache is not None:
        return _full_cfg_cache
    config_file = os.environ.get("RLINF_CONFIG_FILE", "")
    if not config_file:
        raise ValueError("RLINF_CONFIG_FILE not set")
    with open(config_file) as f:
        _full_cfg_cache = yaml.safe_load(f)
    logger.info(f"Loaded full config from {config_file}")
    return _full_cfg_cache


def _get_isaaclab_cfg() -> dict:
    """Return the ``env.train.isaaclab`` section from the cached full config.

    Returns:
        The IsaacLab-specific configuration dictionary. Empty dict if the section is missing.
    """
    return _load_full_cfg().get("env", {}).get("train", {}).get("isaaclab", {})


def _patch_embodiment_tags(cfg: dict) -> None:
    """Add custom embodiment tag to RLinf's EmbodimentTag enum and mapping if needed.

    Reads ``embodiment_tag`` and ``embodiment_tag_id`` from the IsaacLab config section.
    Adds the tag if it is not in RLinf's native registry. If it is, an explicitly configured
    ``embodiment_tag_id`` overrides RLinf's ID, since the projector index must match the one
    the checkpoint was trained with.

    Args:
        cfg: The IsaacLab-specific configuration dictionary (``env.train.isaaclab``).
    """
    # GR00T uses embodiment tags to identify different robots.  Custom robots
    # (like G129+Dex3) need a unique tag string and numeric ID so that the
    # model's tokenizer can map them to the correct action/state dimensions.
    #
    # The numeric ID is the projector index in GR00T's Action Expert Module.
    # Known mapping (from gr00t/data/embodiment_tags.py):
    #   17 = oxe_droid, 24 = gr1, 26 = agibot_genie1, 31 = new_embodiment
    # Default 31 corresponds to the "new_embodiment" slot reserved for
    # fine-tuning on custom robots.
    embodiment_tag = cfg.get("embodiment_tag", "new_embodiment")
    configured_id = cfg.get("embodiment_tag_id")
    tag_id = 31 if configured_id is None else configured_id

    # If tag is already in registry (native or previously added), keep it unless the config
    # pins a different ID. RLinf maps "new_embodiment" to 10, while GR00T N1.5 checkpoints
    # fine-tuned on "new_embodiment" use projector 31.
    if embodiment_tag in embodiment_tags.EMBODIMENT_TAG_MAPPING:
        registered_id = embodiment_tags.EMBODIMENT_TAG_MAPPING[embodiment_tag]
        if configured_id is not None and registered_id != configured_id:
            embodiment_tags.EMBODIMENT_TAG_MAPPING[embodiment_tag] = configured_id
            logger.warning(
                f"Overrode EMBODIMENT_TAG_MAPPING['{embodiment_tag}'] = {registered_id} with the configured"
                f" embodiment_tag_id {configured_id}"
            )
        else:
            logger.info(f"embodiment_tag '{embodiment_tag}' already registered with id {registered_id}")
        return
    # Add to enum
    tag_upper = embodiment_tag.upper().replace("-", "_")
    if not hasattr(embodiment_tags.EmbodimentTag, tag_upper):
        existing_members = {e.name: e.value for e in embodiment_tags.EmbodimentTag}
        existing_members[tag_upper] = embodiment_tag
        NewEmbodimentTag = Enum("EmbodimentTag", existing_members)

        embodiment_tags.EmbodimentTag = NewEmbodimentTag
        logger.info(f"Added EmbodimentTag.{tag_upper} = '{embodiment_tag}'")

    # Add to mapping
    embodiment_tags.EMBODIMENT_TAG_MAPPING[embodiment_tag] = tag_id
    logger.info(f"Added EMBODIMENT_TAG_MAPPING['{embodiment_tag}'] = {tag_id}")


def _patch_gr00t_get_model(cfg: dict) -> None:
    """Monkeypatch RLinf's GR00T ``get_model`` to support custom ``data_config``.

    N1.5 uses ``data_config_class`` from YAML. N1.7 keeps RLinf's native loader,
    which reads the processor from the checkpoint. Embodiment tags are registered for both.

    Args:
        cfg: The IsaacLab-specific configuration dictionary (``env.train.isaaclab``).
    """
    full_cfg = _load_full_cfg()
    validate_image_config(full_cfg)
    # Always ensure embodiment tag is registered
    _patch_embodiment_tags(cfg)
    # N1.7 owns model and processor loading in RLinf.
    data_config_class = cfg.get("data_config_class", "")
    model_type = full_cfg.get("actor", {}).get("model", {}).get("model_type", "gr00t")
    if not data_config_class or model_type == "gr00t_n1d7":
        return

    image_size = (cfg.get("gpu_resize_width"), cfg.get("gpu_resize_height"))
    import rlinf.models.embodiment.gr00t as rlinf_gr00t_mod

    def patched_get_model(model_cfg, torch_dtype=None) -> object:
        """Load a GR00T model with custom ``data_config`` and embodiment tag.

        Args:
            model_cfg: RLinf model configuration object containing ``model_path``,
                ``embodiment_tag``, ``denoising_steps``, ``num_action_chunks``,
                ``obs_converter_type``, and ``rl_head_config``.
            torch_dtype: The torch dtype for the model. Defaults to ``torch.bfloat16``.

        Raises:
            FileNotFoundError: If ``model_cfg.model_path`` does not exist.

        Returns:
            The loaded GR00T model instance.
        """
        if torch_dtype is None:
            torch_dtype = torch.bfloat16

        # Handle custom embodiment (we only get here if tag was not natively supported)
        from gr00t.experiment.data_config import load_data_config
        from rlinf.models.embodiment.gr00t.gr00t_n1d5.gr00t_action_model import GR00T_N1_5_ForRLActionPrediction
        from rlinf.models.embodiment.gr00t.utils import replace_dropout_with_identity
        from rlinf.utils.patcher import Patcher

        # Apply RLinf's standard EmbodimentTag patches
        Patcher.clear()
        Patcher.add_patch(
            "gr00t.data.embodiment_tags.EmbodimentTag",
            "rlinf.models.embodiment.gr00t.embodiment_tags.EmbodimentTag",
        )
        Patcher.add_patch(
            "gr00t.data.embodiment_tags.EMBODIMENT_TAG_MAPPING",
            "rlinf.models.embodiment.gr00t.embodiment_tags.EMBODIMENT_TAG_MAPPING",
        )
        Patcher.apply()

        data_config = load_data_config(data_config_class)
        modality_config = data_config.modality_config()
        modality_transform = data_config.transform()

        model_path = Path(model_cfg.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {model_path}")

        # rl_model_path: optional path to an RLinf checkpoint with full_weights.pt
        rl_model_path = getattr(model_cfg, "rl_model_path", None)

        model = GR00T_N1_5_ForRLActionPrediction.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            embodiment_tag=model_cfg.embodiment_tag,
            modality_config=modality_config,
            modality_transform=modality_transform,
            denoising_steps=model_cfg.denoising_steps,
            output_action_chunks=model_cfg.num_action_chunks,
            obs_converter_type=model_cfg.obs_converter_type,
            tune_visual=False,
            tune_llm=False,
            rl_head_config=model_cfg.rl_head_config,
        )

        if image_size[0] is not None:
            # Validation guarantees paired, matching train/eval sizes; preserve checkpoint metadata.
            input_metadata = model.metadata.model_copy(deep=True)
            for video in input_metadata.modalities.video.values():
                video.resolution = image_size
            modality_transform.set_metadata(input_metadata)

        if rl_model_path:
            rl_weights = Path(rl_model_path) / "actor" / "model_state_dict" / "full_weights.pt"
            if not rl_weights.exists():
                raise FileNotFoundError(
                    f"rl_model_path={rl_model_path}: cannot find full_weights.pt "
                    f"(tried directly and under actor/model_state_dict/)"
                )
            logger.info(f"Loading RL finetuned weights from {rl_weights}")
            state_dict = torch.load(rl_weights, map_location="cpu", weights_only=True)
            model.load_state_dict(state_dict, strict=False)

        model.to(torch_dtype)
        if model_cfg.rl_head_config.add_value_head:
            model.action_head.value_head._init_weights()
        if model_cfg.rl_head_config.disable_dropout:
            replace_dropout_with_identity(model)

        logger.info(f"Loaded GR00T model with embodiment_tag='{model_cfg.embodiment_tag}'")
        return model

    rlinf_gr00t_mod.get_model = patched_get_model
    logger.info(f"Patched get_model for data_config_class='{data_config_class}'")


def _register_gr00t_converters(cfg: dict) -> None:
    """Register GR00T obs/action converters for IsaacLab tasks.

    Reads ``obs_converter_type`` from the YAML config (``env.train.isaaclab.obs_converter_type``)
    and registers the corresponding observation and action conversion functions into
    RLinf's ``simulation_io`` registry.

    Args:
        cfg: The IsaacLab-specific configuration dictionary (``env.train.isaaclab``).
    """
    from rlinf.models.embodiment.gr00t import simulation_io

    obs_converter_type = cfg.get("obs_converter_type", "dex3")
    simulation_io.OBS_CONVERSION.setdefault(obs_converter_type, _convert_isaaclab_obs_to_gr00t)
    for registry in (simulation_io.ACTION_CONVERSION_N1D5, simulation_io.ACTION_CONVERSION_N1D7):
        registry.setdefault(obs_converter_type, _convert_gr00t_to_isaaclab_action)


def _convert_isaaclab_obs_to_gr00t(env_obs: dict) -> dict:
    """Convert IsaacLab env observations to GR00T format.

    Uses ``gr00t_mapping`` from the YAML config (``env.train.isaaclab.gr00t_mapping``)
    to map IsaacLab observation keys to GR00T-expected keys.

    Args:
        env_obs: Observation dictionary from ``_wrap_obs`` with the following keys:

            - ``"main_images"``: ``(B, H, W, C)`` torch tensor.
            - ``"extra_view_images"``: ``(B, N, H, W, C)`` torch tensor.
            - ``"states"``: ``(B, D)`` torch tensor.
            - ``"task_descriptions"``: list of strings.

    Returns:
        A dictionary with GR00T-formatted observations (numpy arrays with a time
        dimension, e.g. ``(B, T=1, H, W, C)``).
    """
    groot_obs = {}
    # Load mapping config from YAML or env var
    cfg = _get_isaaclab_cfg()
    gr00t_mapping = cfg.get("gr00t_mapping", {})
    video_mapping = gr00t_mapping.get("video", {})
    state_mapping = gr00t_mapping.get("state", [])
    # Convert main_images -> video.xxx
    if "main_images" in env_obs:
        main = env_obs["main_images"]
        gr00t_key = video_mapping.get("main_images", "video.room_view")
        if isinstance(main, torch.Tensor):
            # (B, H, W, C) -> (B, T=1, H, W, C)
            groot_obs[gr00t_key] = main.unsqueeze(1).cpu().numpy()
    # Convert extra_view_images -> video.xxx
    if "extra_view_images" in env_obs:
        extra = env_obs["extra_view_images"]  # (B, N, H, W, C)
        extra_keys = video_mapping.get("extra_view_images", [])
        if isinstance(extra, torch.Tensor):
            for i, key in enumerate(extra_keys):
                if i < extra.shape[1]:
                    # (B, H, W, C) -> (B, T=1, H, W, C)
                    groot_obs[key] = extra[:, i].unsqueeze(1).cpu().numpy()
    # Convert states -> state.xxx with slicing
    if "states" in env_obs and state_mapping:
        states = env_obs["states"]  # (B, D)
        if isinstance(states, torch.Tensor):
            states_np = states.unsqueeze(1).cpu().numpy()  # (B, T=1, D)
            for spec in state_mapping:
                gr00t_key = spec.get("gr00t_key")
                slice_range = spec.get("slice", [0, states_np.shape[-1]])
                if gr00t_key:
                    groot_obs[gr00t_key] = states_np[:, :, slice_range[0] : slice_range[1]]

    # Pass through task descriptions
    language_key = gr00t_mapping.get("language", "annotation.human.action.task_description")
    groot_obs[language_key] = env_obs.get("task_descriptions", [])

    return groot_obs


def _convert_gr00t_to_isaaclab_action(action_chunk: dict, chunk_size: int = 1) -> np.ndarray:
    """Convert GR00T action output to IsaacLab env action format.

    Uses ``action_mapping`` from the YAML config (``env.train.isaaclab.action_mapping``)
    to select and order action parts by ``keys`` and apply optional prefix/suffix zero-padding.
    Without ``keys``, the model's dictionary order is preserved.

    Args:
        action_chunk: Dictionary of action arrays from GR00T, each with shape
            ``(B, T, D_i)``.
        chunk_size: Number of time steps to keep from the action chunk. Defaults to 1.

    Returns:
        Concatenated and padded action array with shape ``(B, chunk_size, D)``.
    """

    # Load mapping config from YAML or env var
    cfg = _get_isaaclab_cfg()
    action_mapping = cfg.get("action_mapping", {})
    prefix_pad = action_mapping.get("prefix_pad", 0)
    suffix_pad = action_mapping.get("suffix_pad", 0)

    # Concatenate all action parts
    action_parts = [action_chunk[key][:, :chunk_size, :] for key in action_mapping.get("keys", action_chunk)]
    action_concat = np.concatenate(action_parts, axis=-1)

    # Apply padding
    if prefix_pad > 0 or suffix_pad > 0:
        action_concat = np.pad(
            action_concat,
            ((0, 0), (0, 0), (prefix_pad, suffix_pad)),
            mode="constant",
            constant_values=0,
        )
    return action_concat


def _register_isaaclab_envs() -> None:
    """Register IsaacLab tasks into RLinf's REGISTER_ISAACLAB_ENVS map.

    Register the task selected by the launcher or the train and eval IDs from the YAML config.
    """
    from rlinf.envs.isaaclab import REGISTER_ISAACLAB_ENVS

    full_cfg = _load_full_cfg()
    env_cfg = full_cfg.get("env", {})
    task_override = os.environ.get("ISAACLAB_RLINF_TASK")
    task_ids: list[str] = []
    for section in ("train", "eval"):
        tid = task_override or env_cfg.get(section, {}).get("init_params", {}).get("id", "")
        if tid and tid not in task_ids:
            task_ids.append(tid)

    if not task_ids:
        logger.warning("No task IDs found in YAML config (env.*.init_params.id)")
        return

    logger.info(f"Tasks to register: {task_ids}")

    for task_id in task_ids:
        if task_id in REGISTER_ISAACLAB_ENVS:
            logger.debug(f"Task '{task_id}' already registered, skipping")
            continue

        # Create a generic wrapper class for this task
        env_class = _create_generic_env_wrapper(task_id)
        REGISTER_ISAACLAB_ENVS[task_id] = env_class
        logger.info(f"Registered IsaacLab task '{task_id}' for RLinf")

    logger.debug(f"REGISTER_ISAACLAB_ENVS now contains: {list(REGISTER_ISAACLAB_ENVS.keys())}")


def _final_obs_step(env: ManagerBasedRLEnv, action: torch.Tensor) -> VecEnvStepReturn:
    """Isaac Lab step that keeps the observations of the ended episodes in ``extras["final_obs"]``.

    Configured success observations read their success metric from these terminal observations.
    """
    env.extras.pop("final_obs", None)
    env.extras.pop("images", None)
    env.action_manager.process_action(action.to(env.device))
    if env._physics_handles_actions is None:
        env._handle_physics_actions()
    needs_visualization_step = env.sim.needs_visualization_step
    steps_per_call = env.cfg.decimation if env._physics_handles_decimation else 1
    for _ in range(env.cfg.decimation // steps_per_call):
        env._sim_step_counter += steps_per_call
        if not env._physics_handles_actions:
            env.action_manager.apply_action()
            env.scene.write_data_to_sim()
        env.sim.step(visualize=False)
        if env._sim_step_counter % env.cfg.sim.render_interval == 0 and needs_visualization_step:
            env.sim.step_visualization(skip_app_pumping=not env.render_enabled)
        env.scene.update(dt=env.physics_dt * steps_per_call)

    env.episode_length_buf += 1
    env.common_step_counter += 1
    env.reset_buf = env.termination_manager.compute()
    env.reset_terminated = env.termination_manager.terminated
    env.reset_time_outs = env.termination_manager.time_outs
    env.reward_buf = env.reward_manager.compute(dt=env.step_dt)

    env_ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
    if len(env_ids) > 0:
        env.extras["final_obs"] = env.observation_manager.compute()
        env._reset_idx(env_ids)
        env.sim.forward()
        if env.render_enabled and needs_visualization_step and env.has_rtx_sensors:
            for _ in range(env.cfg.num_rerenders_on_reset):
                env.sim.step_visualization()

    env.command_manager.compute(dt=env.step_dt)
    if "interval" in env.event_manager.active_terms:
        env.event_manager.apply(mode="interval", dt=env.step_dt)
    for recorder in env.video_recorders:
        recorder.step()
    env.obs_buf = env.observation_manager.compute(update_history=True)
    return env.obs_buf, env.reward_buf, env.reset_terminated, env.reset_time_outs, env.extras


def _step_with_terminal_success(env, actions: torch.Tensor, auto_reset: bool) -> tuple:
    """Use RLinf's step, preserving terminal info when explicit success metrics need it."""
    if not env._isaaclab_cfg.get("success_observation"):
        return IsaaclabBaseEnv.step(env, actions, auto_reset)
    obs, reward, terminated, truncated, raw_info = env.env.step(actions)
    reward, terminated, truncated = reward.clone(), terminated.clone(), truncated.clone()
    final_obs = raw_info.get("final_obs")
    if final_obs is None:
        if terminated.any():
            raise RuntimeError("Configured success_observation requires pre-reset final_obs on termination.")
        terminal_success = torch.zeros_like(terminated, dtype=torch.bool)
    else:
        success_cfg = env._isaaclab_cfg["success_observation"]
        terminal_success = (
            torch.as_tensor(final_obs[success_cfg["group"]][success_cfg["key"]], device=env.device, dtype=torch.bool)
            .reshape(env.num_envs)
            .clone()
        )
    obs = env._wrap_obs(obs)
    env._elapsed_steps += 1
    truncated = (env.elapsed_steps >= env.cfg.max_episode_steps) | truncated
    dones = terminated | truncated
    if env._chunk_outcome is not None:
        active = env._chunk_outcome < 0
        terminal_success &= active
        env._chunk_outcome = torch.where(
            active & dones, (terminated & terminal_success).to(torch.int8), env._chunk_outcome
        )
    info = env._record_metrics(reward, terminated, {}, terminal_success)
    if env.ignore_terminations:
        terminated.zero_()
    if auto_reset and env.auto_reset and dones.any():
        obs, info = env._handle_auto_reset(dones, obs, info)
    return obs, reward, terminated, truncated, info


def _create_generic_env_wrapper(task_id: str) -> type:
    """Create a generic wrapper class for an IsaacLab task.

    The wrapper class will load the task configuration at runtime
    (after the simulation runtime starts) and configure observation mapping accordingly.

    Task discovery and configuration imports stay in the simulator subprocess.
    Actor and rollout workers only load the lightweight launcher interfaces.

    Args:
        task_id: The gymnasium task ID.

    Returns:
        A class that inherits from IsaaclabBaseEnv.
    """
    _task_id = task_id

    class IsaacLabGenericEnv(IsaaclabBaseEnv):
        """Generic environment wrapper for IsaacLab tasks.

        Config is read from the YAML file via ``_get_isaaclab_cfg()``.
        """

        def __init__(self, cfg, num_envs: int, seed_offset: int, total_num_processes: int, worker_info):
            """Initialize the generic IsaacLab environment wrapper.

            Args:
                cfg: RLinf environment configuration object.
                num_envs: Number of parallel environments.
                seed_offset: Seed offset for reproducibility.
                total_num_processes: Total number of worker processes.
                worker_info: RLinf worker metadata.
            """
            self._isaaclab_cfg = {**_get_isaaclab_cfg(), **(cfg.get("isaaclab", {}) if cfg is not None else {})}
            self._image_options = {
                "height": self._isaaclab_cfg.get("gpu_resize_height"),
                "width": self._isaaclab_cfg.get("gpu_resize_width"),
            }
            super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)

            self._hold_pose_on_midchunk_reset = self._isaaclab_cfg.get("hold_pose_on_midchunk_reset", False)
            self._chunk_done = None
            self._hold_actions = None
            self._chunk_outcome = None

        def _record_metrics(self, step_reward, terminations, infos, terminal_success=None):
            """Record configured success signals, falling back to task termination for existing recipes."""

            # RLinf may suppress terminations after this callback; Isaac Lab has already reset.
            if self._chunk_done is not None:
                self._chunk_done |= terminations
            episode_info = {}
            self.returns += step_reward
            success = terminations.bool()
            if terminal_success is not None:
                success = success & terminal_success
                episode_info["success_at_end"] = (
                    success.clone() if self._chunk_outcome is None else self._chunk_outcome > 0
                )
            self.success_once = self.success_once | success
            episode_info["success_once"] = self.success_once.clone()
            episode_info["return"] = self.returns.clone()
            episode_info["episode_len"] = self.elapsed_steps.clone()
            episode_info["reward"] = episode_info["return"] / episode_info["episode_len"]
            # Terminal RGB may be large. Only metrics need to survive in RLinf's rollout info list.
            return {"episode": episode_info}

        def chunk_step(self, chunk_actions):
            """Preserve the first completed episode's metrics and optionally retire stale actions."""
            if self._hold_pose_on_midchunk_reset:
                chunk_actions = chunk_actions.to(self.device)
                self._chunk_done = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            # -1 means active, 0 means failure/timeout, 1 means success in this action chunk.
            self._chunk_outcome = (
                torch.full_like(self.success_once, -1, dtype=torch.int8)
                if self._isaaclab_cfg.get("success_observation")
                else None
            )
            try:
                return super().chunk_step(chunk_actions)
            finally:
                self._chunk_done = self._hold_actions = self._chunk_outcome = None

        def step(self, actions=None, auto_reset=True):
            """Hold reset joints until the next chunk supplies actions for the new episode."""
            if self._chunk_done is not None and self._hold_actions is not None:
                hold = self._hold_actions.to(actions)
                if hold.shape[-1] != actions.shape[-1]:
                    mapping = self._isaaclab_cfg.get("action_mapping", {})
                    hold = torch.nn.functional.pad(hold, (mapping.get("prefix_pad", 0), mapping.get("suffix_pad", 0)))
                actions = torch.where(self._chunk_done[:, None].to(actions.device), hold, actions)
            obs, reward, terminated, truncated, info = _step_with_terminal_success(self, actions, auto_reset)
            if self._chunk_done is not None:
                self._chunk_done |= truncated
                self._hold_actions = obs["states"]
            return obs, reward, terminated, truncated, info

        def _make_env_function(self) -> collections.abc.Callable:
            """Create the environment factory function.

            This function runs in a child process (via ``SubProcIsaacLabEnv``).
            Task imports and registration happen in the simulator child process.

            Returns:
                A callable that creates and returns the IsaacLab environment and sim app.
            """

            def make_env_isaaclab() -> tuple:
                """Create the IsaacLab environment inside the child process.

                Returns:
                    A tuple of ``(env, sim_app)`` where ``env`` is the unwrapped
                    gymnasium environment and ``sim_app`` stops the simulation runtime on ``close()``.
                """
                # Importing isaaclab_tasks registers its tasks. Keep that work in the simulator
                # child rather than also registering tasks in actor and rollout workers.
                from isaaclab_tasks.utils import parse_env_cfg

                isaaclab.cli.load_external_tasks()
                isaac_env_cfg = parse_env_cfg(
                    self.isaaclab_env_id,
                    num_envs=self.cfg.init_params.num_envs,
                    overrides=list(self.cfg.init_params.get("env_overrides", None) or ()),
                )
                sim_app = contextlib.ExitStack()
                # Each RLinf env worker owns one GPU; Kit's renderer enumerates GPUs through Vulkan, which
                # ignores CUDA_VISIBLE_DEVICES, so pin it to the worker's GPU or concurrent workers crash it.
                sim_app.enter_context(
                    isaaclab.app.launch_simulation(isaac_env_cfg, {"enable_cameras": True, "multi_gpu": False})
                )

                # success observations read terminal observations; a task that declares its own step owns them
                success_step = _final_obs_step if self._isaaclab_cfg.get("success_observation") else None
                isaac_env_cfg.step_fn = isaac_env_cfg.step_fn or success_step
                env = gym.make(self.isaaclab_env_id, cfg=isaac_env_cfg, render_mode="rgb_array").unwrapped

                return env, sim_app

            return make_env_isaaclab

        def _wrap_obs(self, obs: dict) -> dict:
            """Convert IsaacLab observations to the RLinf format.

            The output format matches i4h's convention:

            - ``"main_images"``: ``(B, H, W, C)`` — single main camera.
            - ``"extra_view_images"``: ``(B, N, H, W, C)`` — stacked extra cameras.
            - ``"states"``: ``(B, D)`` — concatenated state vector.
            - ``"task_descriptions"``: ``list[str]`` — task descriptions.
            Split configuration is resolved once when the worker is initialized.

            Args:
                obs: Raw observation dictionary from the IsaacLab environment.

            Returns:
                A dictionary with observations mapped to the RLinf convention.
            """
            # import torch

            policy_obs = obs.get("policy", obs)
            camera_obs = obs.get("camera_images", {})

            cfg = self._isaaclab_cfg
            # Get task description from config
            task_desc = cfg.get("task_description", "") or self.task_description
            rlinf_obs = {
                "task_descriptions": [task_desc] * self.num_envs,
            }

            if not cfg:
                logger.warning("IsaacLab config is empty, returning minimal observation")
                return rlinf_obs

            # main_images: single camera key -> (B, H, W, C)
            main_key = cfg.get("main_images")
            if main_key and main_key in camera_obs:
                rlinf_obs["main_images"] = resize_images(camera_obs[main_key], **self._image_options)

            # extra_view_images: camera key(s) -> stack to (B, N, H, W, C)
            extra_keys = cfg.get("extra_view_images")
            if extra_keys:
                if isinstance(extra_keys, str):
                    extra_keys = [extra_keys]
                extra_imgs = [
                    resize_images(camera_obs[k], **self._image_options) for k in extra_keys if k in camera_obs
                ]
                if extra_imgs:
                    rlinf_obs["extra_view_images"] = torch.stack(extra_imgs, dim=1)

            # states: list of state specs -> concatenate to (B, D)
            # Each spec: string "key" or dict {"key": "...", "slice": [start, end]}
            state_specs = cfg.get("states")
            if state_specs:
                state_parts = []
                for spec in state_specs:
                    if isinstance(spec, str):
                        state = policy_obs.get(spec)
                        if state is not None:
                            state_parts.append(state)
                    elif isinstance(spec, collections.abc.Mapping):
                        state = policy_obs.get(spec.get("key"))
                        if state is not None:
                            slice_range = spec.get("slice")
                            if slice_range:
                                state = state[:, slice_range[0] : slice_range[1]]
                            state_parts.append(state)
                if state_parts:
                    rlinf_obs["states"] = torch.cat(state_parts, dim=-1)

            return rlinf_obs

        def add_image(self, obs: dict) -> np.ndarray | None:
            """Get image for video logging.

            Args:
                obs: Raw observation dictionary from the IsaacLab environment.

            Returns:
                A numpy array of shape ``(H, W, C)`` for the first environment, or
                ``None`` if no camera image is available.
            """
            camera_obs = obs.get("camera_images", {})
            cfg = self._isaaclab_cfg
            # Try main_images key, fallback to first available camera
            main_key = cfg.get("main_images")
            if main_key and main_key in camera_obs:
                return camera_obs[main_key][0].cpu().numpy()
            for img in camera_obs.values():
                return img[0].cpu().numpy()
            return None

    return IsaacLabGenericEnv
