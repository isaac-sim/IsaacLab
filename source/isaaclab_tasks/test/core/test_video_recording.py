# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""End-to-end video recording tests covering standalone Newton and camera VideoRecorder sources.

Each test steps a cartpole environment with one or more recorders attached, writes real mp4 clips and
reads them back to verify that they are non-black and, for synchronous render sources, show motion.
"""

import pytest

from isaaclab.visualizers import VisualizerCfg, WindowCfg

try:
    from moviepy.editor import VideoFileClip
except ImportError:
    pytest.skip("moviepy is not installed; install with: pip install 'moviepy<2'", allow_module_level=True)

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation(cfg=NewtonCfg(), visualizer=["newton"])

import os
import tempfile

import numpy as np
import torch
from isaaclab_visualizers.newton import NewtonGLBackendCfg

import isaaclab.sim as sim_utils
from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

pytestmark = pytest.mark.isaacsim_ci

_CLIP = 20  # frames per clip
_STEPS = 30  # env steps: enough for one full clip plus close() flush
_MIN_NONZERO_RATIO = 0.005
_MIN_MOTION_STD = 0.1
_SEED = 42


def _recorder_cfg(output_dir: str, source: str, prefix: str = "clip") -> VideoRecorderCfg:
    cfg = VideoRecorderCfg()
    cfg.source = source
    cfg.output_dir = output_dir
    cfg.video_length = _CLIP
    cfg.video_interval = 0
    cfg.fps = 10
    cfg.output_filename_prefix = prefix
    return cfg


def _cartpole_cfg_newton(*, num_envs: int = 1):
    from isaaclab_tasks.core.cartpole.cartpole_direct_env_cfg import CartpoleEnvCfg

    cfg = CartpoleEnvCfg()
    cfg.seed = _SEED
    cfg.scene.num_envs = num_envs
    cfg.sim.physics = NewtonCfg(solver_cfg=MJWarpSolverCfg())
    return cfg


def _cartpole_camera_cfg_newton(*, num_envs: int = 1):
    from isaaclab_tasks.utils import resolve_task_config

    cfg, _ = resolve_task_config(
        "Isaac-Cartpole-Camera-Direct",
        "",
        overrides=("physics=newton_mjwarp", "renderer=newton_warp"),
    )
    cfg.seed = _SEED
    cfg.scene.num_envs = num_envs
    return cfg


def _run_cartpole(env_cfg) -> None:
    from isaaclab_tasks.core.cartpole.cartpole_direct_env import CartpoleEnv

    sim_utils.create_new_stage(set_current=True)
    env = CartpoleEnv(env_cfg)
    try:
        env.reset()
        actions = torch.zeros(env.num_envs, *env.action_space.shape[1:], device=env.device)
        for _ in range(_STEPS):
            env.step(actions)
    finally:
        env.close()


def _run_cartpole_camera(env_cfg) -> None:
    from isaaclab_tasks.core.cartpole.cartpole_direct_camera_env import CartpoleCameraEnv

    sim_utils.create_new_stage(set_current=True)
    env = CartpoleCameraEnv(env_cfg)
    try:
        assert env.cfg.scene.tiled_camera.renderer_cfg.renderer_type == "newton_warp"
        env.reset()
        # Nonzero action: guarantees clip motion instead of relying on passive pole fall.
        actions = torch.ones(env.num_envs, *env.action_space.shape[1:], device=env.device)
        for _ in range(_STEPS):
            env.step(actions)
    finally:
        env.close()


def _read_frames(clip_path: str) -> list[np.ndarray]:
    clip = VideoFileClip(clip_path)
    frames = [f.astype(np.float32) for f in clip.iter_frames()]
    clip.close()
    return frames


def _assert_clip_nonblack(clip_path: str, label: str) -> list[np.ndarray]:
    assert os.path.exists(clip_path), f"{label}: clip not written to {clip_path}"
    assert os.path.getsize(clip_path) > 0, f"{label}: clip file is empty"
    frames = _read_frames(clip_path)
    assert frames, f"{label}: no frames in clip"
    nonzero_ratios = [np.count_nonzero(f) / f.size for f in frames]
    assert max(nonzero_ratios) >= _MIN_NONZERO_RATIO, (
        f"{label}: all frames appear black (max non-zero ratio {max(nonzero_ratios):.4f})"
    )
    return frames


def _assert_clip_has_content(clip_path: str, label: str) -> None:
    """Non-black + motion check. Use only for synchronous render sources."""
    frames = _assert_clip_nonblack(clip_path, label)
    temporal_std = np.stack(frames).std(axis=0).mean()
    assert temporal_std >= _MIN_MOTION_STD, (
        f"{label}: no motion detected (temporal std={temporal_std:.3f} < {_MIN_MOTION_STD})"
    )


def test_headless_newton_recorders_share_visualizer():
    """Two source='viz:newton' recorders share one headless Newton GL visualizer and write non-black clips."""
    with tempfile.TemporaryDirectory() as output_dir:
        env_cfg = _cartpole_cfg_newton(num_envs=1)
        env_cfg.sim.visualizer_cfgs = [
            VisualizerCfg(headless=True, window=WindowCfg(size=(320, 240)), backend=NewtonGLBackendCfg())
        ]
        env_cfg.video_recorders = [
            _recorder_cfg(output_dir, "viz:newton", prefix="first"),
            _recorder_cfg(output_dir, "viz:newton", prefix="second"),
        ]
        _run_cartpole(env_cfg)
        for prefix in ("first", "second"):
            _assert_clip_nonblack(os.path.join(output_dir, f"{prefix}_0000.mp4"), f"newton-{prefix}")


def test_multiple_recorders_simultaneous():
    """Newton GL viewport (``viz:newton``) and tiled camera sensor (``sensor:tiled_camera``) record simultaneously."""
    with tempfile.TemporaryDirectory() as output_dir:
        env_cfg = _cartpole_camera_cfg_newton(num_envs=1)
        env_cfg.sim.visualizer_cfgs = [
            VisualizerCfg(headless=True, window=WindowCfg(size=(320, 240)), backend=NewtonGLBackendCfg())
        ]
        env_cfg.video_recorders = [
            _recorder_cfg(output_dir, "viz:newton", prefix="viewport"),
            _recorder_cfg(output_dir, "sensor:tiled_camera", prefix="sensor"),
        ]
        _run_cartpole_camera(env_cfg)
        _assert_clip_nonblack(os.path.join(output_dir, "viewport_0000.mp4"), "multi-newton-viewport")
        _assert_clip_has_content(os.path.join(output_dir, "sensor_0000.mp4"), "multi-sensor")
