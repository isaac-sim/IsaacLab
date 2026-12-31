# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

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

    cfg = EnvCfg()
    sim = SimulationContext(cfg.sim)

    class Env(ManagerBasedRLEnv):
        def load_managers(self):
            assert sim_utils.get_current_stage() is sim.stage
            super().load_managers()

    with sim_utils.use_stage(sim_utils.create_new_stage(set_current=False)):  # Another simulation's stage is current
        env = Env(cfg=cfg, sim=sim)
    assert env.sim is sim
    return env


def create_direct_rl_env(render_interval: int):
    """Create a direct RL environment."""

    @configclass
    class EnvCfg(DirectRLEnvCfg):
        """Configuration for the test environment."""

        decimation: int = 4
        action_space: int = 0
        observation_space: int = 0
        episode_length_s: float = 100.0
        sim: SimulationCfg = SimulationCfg(
            dt=0.005,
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
            physics_cb(physics_dt)
            return original_physics_step(*args, **kwargs)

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

    finally:
        # Restore original step methods
        if viz is not None and original_step is not None:
            viz.step = original_step
        if env is not None and original_physics_step is not None:
            env.sim.backend_manager.step = original_physics_step
        # Close environment (this also closes its SimulationContext; a failed construction closes it too)
        if env is not None:
            env.close()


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


def test_headless_visualization_runs_only_on_demand():
    """Regression test for issue #6316.

    Offscreen recording alone must not trigger a visualization step in the decimation loop.
    The recording wrapper requests frames on demand through :meth:`render`.
    """
    env = None
    original_render = None
    try:
        sim_utils.create_new_stage()

        env = create_manager_based_env_no_visualizer(render_interval=1)
        env.reset()

        assert not env.sim.needs_visualization_step, "offscreen-only capture must stay on demand (issue #6316)"
        assert not env.sim.visualizers, "expected no visualizers for the offscreen-only case"

        # Count calls into sim.step_visualization().
        render_calls = {"n": 0}
        original_render = env.sim.step_visualization

        def counting_render(*args, **kwargs):
            render_calls["n"] += 1
            return original_render(*args, **kwargs)

        env.sim.step_visualization = counting_render  # type: ignore[method-assign]

        actions = torch.zeros((env.num_envs, 0), device=env.device)
        for _ in range(10):
            env.step(action=actions)

        # No per-step rendering while no frame is requested.
        assert render_calls["n"] == 0, (
            f"offscreen-only stepping called step_visualization() {render_calls['n']} times (issue #6316)"
        )

        # On demand (what RecordVideo does to grab a frame) rendering still works.
        env.sim.step_visualization()
        assert render_calls["n"] == 1, "explicit visualization step must still run"

    finally:
        if env is not None and original_render is not None:
            env.sim.step_visualization = original_render  # type: ignore[method-assign]
        if env is not None:
            env.close()
