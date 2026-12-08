# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# need to set "enable_cameras" true to be able to do rendering tests

from isaaclab_newton.physics import NewtonCfg

from isaaclab.test.utils import launch_test_simulation
from isaaclab.visualizers import VisualizerCfg

launch_test_simulation(cfg=NewtonCfg(), visualizer=["newton"])

import pytest
import torch
from isaaclab_visualizers.newton import NewtonGLBackendCfg, NewtonGLVisualizer

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import (
    DirectRLEnv,
    DirectRLEnvCfg,
    ManagerBasedEnv,
    ManagerBasedEnvCfg,
    ManagerBasedRLEnv,
    ManagerBasedRLEnvCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass

pytestmark = [pytest.mark.integration, pytest.mark.rendering, pytest.mark.isaacsim_ci]


@configclass
class EmptyManagerCfg:
    """Empty specifications for the environment."""

    pass


@configclass
class SingleBodySceneCfg(InteractiveSceneCfg):
    """Minimal non-empty scene so Newton can construct a physics model."""

    cube: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.2, 0.2, 0.2),
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),
        ),
    )


def create_manager_based_env(render_interval: int):
    """Create a manager based environment."""

    @configclass
    class EnvCfg(ManagerBasedEnvCfg):
        """Configuration for the test environment."""

        decimation: int = 4
        episode_length_s: float = 100.0
        sim: SimulationCfg = SimulationCfg(
            dt=0.005,
            render_interval=render_interval,
            physics=NewtonCfg(),
            visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg()),
        )
        scene: SingleBodySceneCfg = SingleBodySceneCfg(num_envs=1, env_spacing=1.0)
        actions: EmptyManagerCfg = EmptyManagerCfg()
        observations: EmptyManagerCfg = EmptyManagerCfg()

    return ManagerBasedEnv(cfg=EnvCfg())


def create_manager_based_rl_env(render_interval: int):
    """Create a manager based RL environment."""

    @configclass
    class EnvCfg(ManagerBasedRLEnvCfg):
        """Configuration for the test environment."""

        decimation: int = 4
        episode_length_s: float = 100.0
        sim: SimulationCfg = SimulationCfg(
            dt=0.005,
            render_interval=render_interval,
            physics=NewtonCfg(),
            visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg()),
        )
        scene: SingleBodySceneCfg = SingleBodySceneCfg(num_envs=1, env_spacing=1.0)
        actions: EmptyManagerCfg = EmptyManagerCfg()
        observations: EmptyManagerCfg = EmptyManagerCfg()
        rewards: EmptyManagerCfg = EmptyManagerCfg()
        terminations: EmptyManagerCfg = EmptyManagerCfg()

    return ManagerBasedRLEnv(cfg=EnvCfg())


def create_direct_rl_env(render_interval: int, episode_length_steps: int | None = None):
    """Create a direct RL environment.

    Args:
        render_interval: Render interval in physics steps.
        episode_length_steps: If provided, the episode terminates (via time-out) after this
            many *env* steps.  Useful for testing post-reset re-render paths.
    """
    # Compute episode_length_s from step count when requested
    _dt = 0.005
    _decimation = 4
    _step_dt = _dt * _decimation
    _episode_length_s = (episode_length_steps * _step_dt) if episode_length_steps is not None else 100.0

    @configclass
    class EnvCfg(DirectRLEnvCfg):
        """Configuration for the test environment."""

        decimation: int = _decimation
        action_space: int = 0
        observation_space: int = 0
        episode_length_s: float = _episode_length_s
        sim: SimulationCfg = SimulationCfg(
            dt=_dt,
            render_interval=render_interval,
            physics=NewtonCfg(),
            visualizer_cfgs=VisualizerCfg(backend=NewtonGLBackendCfg()),
        )
        scene: SingleBodySceneCfg = SingleBodySceneCfg(num_envs=1, env_spacing=1.0)

    class Env(DirectRLEnv):
        """Test environment."""

        def _pre_physics_step(self, actions):
            pass

        def _apply_action(self):
            pass

        def _get_observations(self):
            return {}

        def _get_rewards(self):
            return {}

        def _get_dones(self):
            time_out = self.episode_length_buf >= self.max_episode_length
            return torch.zeros_like(time_out), time_out

    return Env(cfg=EnvCfg())


@pytest.fixture
def physics_callback():
    """Create a physics callback for tracking physics steps."""
    physics_time = 0.0
    num_physics_steps = 0

    def callback(dt):
        nonlocal physics_time, num_physics_steps
        physics_time += dt
        num_physics_steps += 1

    return callback, lambda: (physics_time, num_physics_steps)


@pytest.fixture
def render_callback():
    """Create a render callback for tracking render steps."""
    render_time = 0.0
    num_render_steps = 0

    def callback(dt):
        nonlocal render_time, num_render_steps
        render_time += dt
        num_render_steps += 1

    return callback, lambda: (render_time, num_render_steps)


# Each workflow has its own step(). An interval of 10 with decimation 4 is not a multiple of the decimation,
# so render boundaries fall mid-block and a dropped modulo check renders on every sub-step.
@pytest.mark.parametrize("env_type", ["manager_based_env", "manager_based_rl_env", "direct_rl_env"])
@pytest.mark.parametrize("render_interval", [10])
def test_env_rendering_logic(env_type, render_interval, physics_callback, render_callback):
    """Test the rendering logic of the different environment workflows, and that disabling rendering
    between steps skips rendering while physics continues."""
    physics_cb, get_physics_stats = physics_callback
    render_cb, get_render_stats = render_callback

    env = None
    original_physics_step = None
    original_step = None
    viz = None

    try:
        # create a new stage
        sim_utils.create_new_stage()

        # create environment
        if env_type == "manager_based_env":
            env = create_manager_based_env(render_interval)
        elif env_type == "manager_based_rl_env":
            env = create_manager_based_rl_env(render_interval)
        else:
            env = create_direct_rl_env(render_interval)

        # Reset to initialize visualizers (they're created lazily in reset())
        env.reset()

        # Ensure the Newton GL visualizer is active for rendering callbacks.
        assert isinstance(env.sim.visualizers[0], NewtonGLVisualizer)

        # Wrap physics backend step to track physics sub-steps
        original_physics_step = env.sim.backend_manager.step
        physics_dt = env.cfg.sim.dt

        def wrapped_physics_step(*args, **kwargs):
            steps = original_physics_step(*args, **kwargs)
            physics_cb(physics_dt)
            return steps

        env.sim.backend_manager.step = wrapped_physics_step

        # Wrap visualizer step to track render calls
        viz = env.sim.visualizers[0]
        original_step = viz.step
        render_dt = env.cfg.sim.dt * env.cfg.sim.render_interval

        def wrapped_step(dt):
            original_step(dt)
            render_cb(render_dt)

        viz.step = wrapped_step

        # create a zero action tensor for stepping the environment
        actions = torch.zeros((env.num_envs, 0), device=env.device)

        # run the environment and check the rendering logic
        for i in range(10):
            # apply zero actions
            env.step(action=actions)

            # check that we have completed the correct number of physics steps
            _, num_physics_steps = get_physics_stats()
            assert num_physics_steps == (i + 1) * env.cfg.decimation, "Physics steps mismatch"
            # check that we have simulated physics for the correct amount of time
            physics_time, _ = get_physics_stats()
            assert abs(physics_time - num_physics_steps * env.cfg.sim.dt) < 1e-6, "Physics time mismatch"

            # check that we have completed the correct number of rendering steps
            _, num_render_steps = get_render_stats()
            assert num_render_steps == (i + 1) * env.cfg.decimation // env.cfg.sim.render_interval, (
                "Render steps mismatch"
            )
            # check that we have rendered for the correct amount of time
            render_time, _ = get_render_stats()
            assert abs(render_time - num_render_steps * env.cfg.sim.dt * env.cfg.sim.render_interval) < 1e-6, (
                "Render time mismatch"
            )

        # toggle rendering off between steps: standalone visualizers (pumps_app_update=False) keep
        # updating at render_interval, whereas app-pumping visualizers are skipped while physics advances
        env.render_enabled = False
        for i in range(10, 15):
            env.step(action=actions)

            _, num_physics_steps = get_physics_stats()
            assert num_physics_steps == (i + 1) * env.cfg.decimation, "Physics steps mismatch with render_enabled=False"
            _, num_render_steps = get_render_stats()
            assert num_render_steps == (i + 1) * env.cfg.decimation // env.cfg.sim.render_interval, (
                "Standalone visualizer should still step when render_enabled=False"
            )

        _, num_render_steps_before = get_render_stats()
        viz.pumps_app_update = lambda: True  # type: ignore[method-assign]
        for i in range(15, 20):
            env.step(action=actions)

            _, num_physics_steps = get_physics_stats()
            assert num_physics_steps == (i + 1) * env.cfg.decimation, "Physics steps mismatch with render_enabled=False"
            _, num_render_steps = get_render_stats()
            assert num_render_steps == num_render_steps_before, (
                "App-pumping visualizer rendered with render_enabled=False"
            )

    finally:
        # Restore original step methods
        if viz is not None and original_step is not None:
            viz.step = original_step
        if env is not None and original_physics_step is not None:
            env.sim.backend_manager.step = original_physics_step
        # Close environment (this also clears SimulationContext)
        if env is not None:
            env.close()
        else:
            # If env creation failed, still clear the singleton
            SimulationContext.clear_instance()


def create_manager_based_env_no_visualizer(render_interval: int):
    """Create a manager based env with no visualizer (offscreen render only)."""

    @configclass
    class EnvCfg(ManagerBasedEnvCfg):
        """Configuration for the test environment."""

        decimation: int = 4
        episode_length_s: float = 100.0
        # empty visualizer_cfgs => offscreen render is the only possible rendering path
        sim: SimulationCfg = SimulationCfg(
            dt=0.005,
            render_interval=render_interval,
            physics=NewtonCfg(),
            visualizer_cfgs=[],
        )
        scene: SingleBodySceneCfg = SingleBodySceneCfg(num_envs=1, env_spacing=1.0)
        actions: EmptyManagerCfg = EmptyManagerCfg()
        observations: EmptyManagerCfg = EmptyManagerCfg()

    return ManagerBasedEnv(cfg=EnvCfg())


def test_headless_offscreen_render_does_not_pump_kit_every_step():
    """Regression test for issue #6316.

    With headless video recording (offscreen render enabled) but no continuous-rendering
    consumer (GUI, RTX sensors, visualizers, XR), the per-step decimation loop must NOT call
    :meth:`~isaaclab.sim.SimulationContext.render` (which pumps Kit's ``app.update()``). Frames
    are produced on demand only when :meth:`render` is explicitly called (e.g. by the
    ``RecordVideo`` wrapper). Before the fix, ``is_rendering`` reported offscreen rendering as
    continuous rendering, so Kit was pumped on every environment step.
    """
    env = None
    original_render = None
    try:
        sim_utils.create_new_stage()

        env = create_manager_based_env_no_visualizer(render_interval=1)
        # simulate ``--video`` with offscreen render active and rtx_sensors False
        env.sim._has_offscreen_render = True
        env.sim.set_setting("/isaaclab/video/enabled", True)

        env.reset()

        # offscreen render is enabled ...
        assert env.sim.has_offscreen_render, "expected offscreen render to be enabled for this test"
        # ... but it must NOT count as continuous rendering (this is the regression).
        assert not env.sim.is_rendering, "offscreen-only rendering must not report is_rendering=True (issue #6316)"
        assert not env.sim.visualizers, "expected no visualizers for the offscreen-only case"

        # Count calls into sim.render().
        render_calls = {"n": 0}
        original_render = env.sim.render

        def counting_render(*args, **kwargs):
            render_calls["n"] += 1
            return original_render(*args, **kwargs)

        env.sim.render = counting_render  # type: ignore[method-assign]

        actions = torch.zeros((env.num_envs, 0), device=env.device)
        for _ in range(10):
            env.step(action=actions)

        # No per-step rendering while no frame is requested.
        assert render_calls["n"] == 0, (
            f"offscreen-only stepping must not call sim.render() (issue #6316), got {render_calls['n']} calls"
        )

        # On demand (what RecordVideo does to grab a frame) rendering still works.
        env.sim.render()
        assert render_calls["n"] == 1, "explicit on-demand render() must still run"

    finally:
        if env is not None and original_render is not None:
            env.sim.render = original_render  # type: ignore[method-assign]
        if env is not None:
            env.close()
        else:
            SimulationContext.clear_instance()


def test_env_render_false_with_resets(physics_callback, render_callback):
    """Test that render_enabled=False skips post-reset re-renders during short episodes.

    Uses a direct RL env with a 3-step episode so that resets occur during the
    test loop, exercising the post-reset re-render gate.
    """
    physics_cb, get_physics_stats = physics_callback
    render_cb, get_render_stats = render_callback

    env = None
    original_physics_step = None
    original_step = None
    viz = None

    try:
        sim_utils.create_new_stage()

        # 3-step episode: resets will occur at steps 3, 6, 9, ...
        env = create_direct_rl_env(render_interval=1, episode_length_steps=3)

        env.reset()
        assert isinstance(env.sim.visualizers[0], NewtonGLVisualizer)

        original_physics_step = env.sim.backend_manager.step
        physics_dt = env.cfg.sim.dt

        def wrapped_physics_step(*args, **kwargs):
            steps = original_physics_step(*args, **kwargs)
            physics_cb(physics_dt)
            return steps

        env.sim.backend_manager.step = wrapped_physics_step

        viz = env.sim.visualizers[0]
        viz.pumps_app_update = lambda: True  # type: ignore[method-assign]
        env.sim.set_setting("/isaaclab/render/rtx_sensors", True)
        original_step = viz.step
        render_dt = env.cfg.sim.dt * env.cfg.sim.render_interval

        def wrapped_step(dt):
            original_step(dt)
            render_cb(render_dt)

        viz.step = wrapped_step

        actions = torch.zeros((env.num_envs, 0), device=env.device)

        # Disable rendering and run past several episode boundaries
        env.render_enabled = False
        for i in range(10):
            env.step(action=actions)

            # Physics always advances
            _, num_physics_steps = get_physics_stats()
            assert num_physics_steps == (i + 1) * env.cfg.decimation, f"Physics steps mismatch at step {i} with resets"

            # No visualizer rendering should occur — including post-reset re-renders
            _, num_render_steps = get_render_stats()
            assert num_render_steps == 0, (
                f"Expected 0 render steps with render_enabled=False and resets, got {num_render_steps} at step {i}"
            )

    finally:
        if viz is not None and original_step is not None:
            viz.step = original_step
        if env is not None and original_physics_step is not None:
            env.sim.backend_manager.step = original_physics_step
        if env is not None:
            env.close()
        else:
            SimulationContext.clear_instance()
