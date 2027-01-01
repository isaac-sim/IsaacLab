# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Environments that run an MDP2 task on an interactive scene, in place of the managers of manager-based ones."""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, ClassVar, Literal

import gymnasium as gym
import numpy as np
import torch
import warp as wp
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.physics.newton_backend import CAPTURE_LOCK
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from pxr import UsdGeom

from isaaclab.envs.common import VecEnvObs, VecEnvStepReturn, batch_startup_gc
from isaaclab.envs.utils.video_recorder import VideoRecorder
from isaaclab.envs.utils.video_recorder_cfg import parse_video_source
from isaaclab.scene import InteractiveScene
from isaaclab.sensors import Camera, CameraCfg, SensorBase
from isaaclab.sim import SimulationContext
from isaaclab.sim.utils import stage as stage_utils
from isaaclab.sim.utils import use_stage
from isaaclab.utils.seed import configure_seed
from isaaclab.utils.warp import ProxyArray
from isaaclab.visualizers.visualizer_cfg import ImageViewCfg

from isaaclab_experimental import mdp2
from isaaclab_experimental.mdp2 import rng
from isaaclab_experimental.mdp2.fusion import Fusion
from isaaclab_experimental.mdp2.plan import Call

from .mdp2_env_cfg import MDP2EnvCfg, MDP2RLEnvCfg, ResetStep, Stage, Step
from .mdp2_scene_data import InteractiveSceneData
from .mdp2_verify import verify_capture

_SCENE_STATE = (
    "root_link_pose_w",
    "root_com_vel_w",
    "joint_pos",
    "joint_vel",
    "joint_pos_target",
    "joint_effort_target",
)
"""The asset fields that :meth:`MDP2Env.recompose` carries over."""


class MDP2Env:
    """An interactive scene driven by an MDP2 task, like a :class:`~isaaclab.envs.ManagerBasedEnv` without managers.

    A control step applies the actions, steps the physics ``decimation`` times, evaluates the MDP, resets the worlds
    whose episodes ended, renders the cameras, and observes every world, in the order of the config's ``step`` and
    ``reset_step``, with their :class:`~.mdp2_env_cfg.Stage` s. Resets are masks over the worlds, so every step after
    the first replays as CUDA graphs, physics and rendering included: one graph for a fully capturable step, and
    otherwise one per run of capturable work, with the work that cannot be captured run between them.

    :attr:`observations` holds a tensor per concatenated group, flat or in the group's shape, and a dict of tensors,
    one per term with the term's shape and type, per group that is not concatenated.

    Step the environment from Torch's default CUDA stream, which the workers of external terms use too: the
    environment adds no waits between other streams and those that its graphs replay on.
    """

    diagnostics: ClassVar[bool] = False  # Whether evaluate writes the reward and termination of every term
    final_observations: bool = False  # Whether evaluate writes the observations of the worlds that ended
    _budgeted: bool = False  # Whether an episode budget, rather than the ended episodes, decides the worlds to reset

    @batch_startup_gc()
    def __init__(self, cfg: MDP2EnvCfg) -> None:
        _check_step(cfg)
        if cfg.verify_capture:
            # Two throwaway runs of the task, before this one exists: there is one simulation at a time.
            verify_capture(type(self), cfg, cfg.verify_capture)
        self.cfg = cfg
        # The MDP's random streams start from the seed that was set, also when -1 asks for a random one.
        self._seed = 0 if cfg.seed is None else configure_seed(cfg.seed)
        self.sim = SimulationContext(cfg.sim)
        try:
            self._init_sim()
        except Exception:
            self.sim.close()
            raise
        self._is_closed = False

    def _init_sim(self) -> None:
        """Build the scene and the MDP; on failure, the caller clears the simulation context."""
        cfg, sim = self.cfg, self.sim
        # Terms read sensor data in kernels, so sensors refresh every step rather than when their data is read. A
        # shallow copy keeps the entities that were added to the config as attributes, and the caller's config.
        scene_cfg = copy.copy(cfg.scene)
        scene_cfg.lazy_sensor_update = False
        scene_cfg.__dict__.update(_without_renderer_graphs(scene_cfg))
        with use_stage(sim.stage):
            self.scene = InteractiveScene(scene_cfg, sim)
        sim.register_interactive_scene(self.scene)
        with use_stage(sim.stage):
            sim.reset()
        # The cameras render once per control step, the other sensors refresh with every physics step.
        scene = self.scene
        self._all_cameras = {name: sensor for name, sensor in scene.sensors.items() if isinstance(sensor, Camera)}
        sim.backend_manager.set_decimation(cfg.decimation)
        # Newton-native actuators step all substeps in one call.
        self._substeps = cfg.decimation if sim.backend_manager.handles_decimation() else 1
        self.scene_data = InteractiveSceneData(self.scene, sim, self.step_dt, cfg.decimation // self._substeps)
        self.scene_data.update(self.physics_dt)
        self._scene_capturable = self.scene_data.writes_capturable
        self._reset_capturable = self.scene_data.reset_capturable

        self._all_envs = ProxyArray(wp.ones(self.num_envs, dtype=wp.bool, device=self.device))
        self.common_step_counter = 0
        self.extras: dict[str, Any] = {}
        self._capturable = cfg.capture and wp.get_device(self.device).is_cuda
        self._pool = torch.cuda.MemPool() if self._capturable else None  # Torch memory that the graphs use
        self._external: list[mdp2.ExternalWorker] = []  # The workers of the task's external terms
        self._posted: deque[Callable[[MDP2Env], None]] = deque()  # Functions to run where the next step starts
        self._edit: tuple[MDP2EnvCfg, Literal["step", "reset"]] | None = None  # The config to switch to, and where
        self._next: Future[MDP2Env] | None = None  # The environment that a worker builds from it
        with use_stage(sim.stage):
            self._build(cfg.task)
        self.video_recorders = [VideoRecorder(recorder, self) for recorder in cfg.video_recorders]

    def _build(self, task: mdp2.TaskCfg, previous: tuple[mdp2.MDP, mdp2.MDPState] | None = None) -> None:
        """Build the MDP of a task on the scene, and the step that runs it. Without a ``previous`` MDP, run its startup;
        with one, carry its state over, see :func:`~isaaclab_experimental.mdp2.migrate`."""
        builder = mdp2.MDPBuilder(self.scene_data.schema)
        builder.add_task(task)
        mdp = builder.finalize(
            device=self.device,
            backend=self.cfg.backend,
            diagnostics=self.diagnostics,
            final_observations=self.final_observations,
            episode_streams=self.cfg.episode_streams,
        )
        # The cameras that some term reads or a video records render, once per control step, after the resets: for the
        # observations, and for the external actions of the next step.
        read = set(_recorded_cameras(self.cfg.video_recorders))
        for op in mdp.term_ops:
            for selector in op.inputs.values():
                name = selector.name if isinstance(selector, mdp2.Entity) else selector.entity
                if name in self._all_cameras and op.phase is not mdp2.Phase.OBSERVATIONS and not op.supplies:
                    raise ValueError(
                        f"{op.name} reads the camera '{name}': only observations and external actions may read"
                        " cameras. An external action sees the frames of the last step."
                    )
                read.add(name)
        cameras = [camera for name, camera in self._all_cameras.items() if name in read]
        if cameras and Step.RENDER not in self.cfg.step:
            raise ValueError(
                "Cameras are observed or recorded, so MDP2EnvCfg.step must hold Step.RENDER, or they never render."
            )
        state = mdp.state(self.scene_data, seed=self._seed)
        if previous is not None:
            mdp2.migrate(*previous, mdp, state)
        transition = self._transition(mdp)
        # The environment takes the new MDP only once it is valid, so that a rejected task leaves it as it was.
        self.mdp, self.state, self._cameras = mdp, state, cameras
        # The external terms that both tasks have keep their workers; those of the uses that are gone stop.
        workers = mdp2.external_workers(mdp, state, idle=self._idle, post=self.post)
        for worker in self._external:
            if worker not in workers:
                worker.shutdown()
        self._external = workers
        self._render_capturable = self._scene_capturable and all(
            self.sim.get_or_create_backend(camera.cfg.renderer_cfg).is_graphable for camera in self._cameras
        )
        if previous is None:
            # Startup events write scene fields in place, which the scene commits to the solver, and change the model
            # through the assets, such as centers of mass, which the commit's refresh then reads.
            mdp2.startup(self.mdp, self.state, functools.partial(self.scene_data.commit, self._all_envs.warp))
        self.transition = transition
        self._observations = self._views(self.transition.observations)
        # The worlds that a step resets: those whose episodes ended, unless an episode budget restarts only some.
        self._resets = ProxyArray(wp.zeros_like(self.transition.done.warp)) if self._budgeted else self.transition.done

        self.actions = ProxyArray(wp.zeros((self.num_envs, self.mdp.action_dim), dtype=wp.float32, device=self.device))
        # The worlds whose scene writes a step commits: those reset, and those where an interval event wrote.
        self._event_worlds = self.state.arrays.get("event_worlds")
        if self._event_worlds is not None:
            self._commit_mask = ProxyArray(wp.zeros(self.num_envs, dtype=wp.bool, device=self.device))

        # The physics steps in the graphs where the backend captures its step and every actuator it runs.
        self._physics_capturable = self.scene_data.physics_capturable
        self._work = self._step_work()  # The work of a step, in order, each with whether a graph can capture it
        self._runs: list[Callable[[], None]] | None = None  # The captured step: graph replays and the work between them
        self._step_graph: wp.Graph | None = None  # The captured step, where it is one graph
        self.num_graphs = 0  # CUDA graphs that one captured step replays
        self._stepped = False

    @property
    def num_envs(self) -> int:
        return self.scene.num_envs

    @property
    def device(self) -> str:
        return self.sim.device

    @property
    def physics_dt(self) -> float:
        return self.cfg.sim.dt

    @property
    def step_dt(self) -> float:
        return self.cfg.sim.dt * self.cfg.decimation

    @property
    def is_captured(self) -> bool:
        """Whether steps replay as CUDA graphs."""
        return self._runs is not None

    @property
    def observations(self) -> VecEnvObs:
        """The observations of every group, as Torch views of buffers that each step overwrites."""
        return self._observations

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[VecEnvObs, dict]:
        """Reset every world and return their observations. A seed also reseeds the MDP's random streams.

        With :attr:`~MDP2EnvCfg.episode_streams`, a seed also numbers the episodes from 0 again, and
        ``options={"episode_number": k}`` numbers them from ``k``, so that the worlds rerun episodes ``k``, ``k + 1``,
        ... of a run with the same seed.
        """
        if self._edit is not None and self._edit[1] == "reset":
            self._switch()
        number = (options or {}).get("episode_number")
        if number is not None and not self.mdp.episode_streams:
            raise ValueError("Resetting to an episode number needs MDP2EnvCfg.episode_streams.")
        if seed is not None:
            seed = configure_seed(seed)
            # In place: captured graphs hold the buffer's address.
            self.state.rng.torch.copy_(rng.streams(seed, self.mdp.streams, self.num_envs, self.device))
            if self.mdp.episode_streams:
                self.state.arrays["rng_keys"].torch.copy_(rng.keys(seed, self.mdp.streams, self.device))
                self.state.next_episode_number.torch.zero_()
        if number is not None:
            self.state.next_episode_number.torch.fill_(number)
        with CAPTURE_LOCK:
            for _, work in self._reset_work(self._all_envs):
                work()
            self._render()
            mdp2.observe(self.mdp, self.state, self.transition.observations, self._all_envs)
        return self.observations, self.extras

    def step(self, action: torch.Tensor) -> tuple[VecEnvObs, dict]:
        """Apply the actions, step the physics, reset the worlds whose episodes ended, and observe."""
        self._step_or_replay(action)
        return self.observations, self.extras

    def update_task(self, task: mdp2.TaskCfg, truncate: bool = True) -> None:
        """Replace the task by another on the same scene, such as with a reward added or removed, and keep running.

        The state of the uses that both tasks have carries over, see :func:`~isaaclab_experimental.mdp2.migrate`: term
        state, timers, histories, commands, progress, random streams, and tunable values; other reward weights and
        params are the new task's. With
        ``truncate``, every world starts a new episode, so that no episode mixes two tasks; otherwise episodes go on.
        The next step captures its graphs again, which compiles the kernels of a new task once, in about a second.
        Startup events run once, when the environment is created: those that the new task adds do not run.
        With an episode budget, the new task starts a new evaluation, so it truncates the episodes.
        """
        if self._edit is not None:
            raise RuntimeError("The environment switches to a recomposed config, which replaces the task.")
        if not truncate and self._budgeted:
            raise ValueError(
                "With an episode budget, a new task starts a new evaluation: update it with truncate=True."
            )
        with use_stage(self.sim.stage):  # Terms read prims when they initialize
            self._build(task, previous=(self.mdp, self.state))
        self.cfg.task = task
        self._bind()
        if truncate:
            self.reset()

    def recompose(self, cfg: MDP2EnvCfg, at: Literal["step", "reset"] = "reset") -> None:
        """Switch to an environment of another config, such as with an object and a reward added, and keep running.

        A worker thread builds the environment while this one steps, once its steps are captured. With ``at="step"``,
        the first step that finds it built switches to it and goes on with the episodes, which needs actions of the
        same width and the same terrain. With ``at="reset"``, the next :meth:`reset` switches to it, and waits for it.
        Either raises the errors of the build or the switch, and this environment then keeps running.

        The root and joint states carry over by entity and joint name, and the state of the uses that both tasks have
        as in :meth:`update_task`, which is faster where only the task changes. An entity whose ``init_state`` changed
        starts from the new one. Startup events run. Get spaces, views and buffers again after the switch, when
        :attr:`cfg` is the new config; do not change the config before it.
        Until then, only :meth:`step` and :meth:`reset` may launch Warp work beside the build.
        Both need Newton physics without a viewer or video recorders, and the same number of worlds.
        """
        if self._edit is not None:
            raise RuntimeError("The environment already switches to another config.")
        for physics in (self.cfg.sim.physics, cfg.sim.physics):
            if not (physics is None or isinstance(physics, NewtonCfg)):
                raise ValueError("Recomposing needs Newton physics: only it runs several simulations in a process.")
        if self.sim.needs_visualization_step or self.video_recorders or cfg.video_recorders:
            raise ValueError("Recomposing needs an environment without a viewer or video recorders.")
        if cfg.scene.num_envs != self.num_envs:
            raise ValueError(f"Expected a scene of {self.num_envs} worlds, got {cfg.scene.num_envs}.")
        self._edit = cfg, at

    def _bind(self) -> None:
        """Bind what an environment derives from the MDP, after it was built."""

    def tune(
        self,
        path: str,
        value: Any,
        worlds: slice | Sequence[int] | torch.Tensor | None = None,
        at: Literal["reset", "step"] = "reset",
    ) -> None:
        """Change a value of the task declared :class:`~isaaclab_experimental.mdp2.Tunable`, such as
        ``"rewards.track.weight"``, in some or all worlds, at their next reset or from the next step. Captured steps
        keep replaying. See :func:`~isaaclab_experimental.mdp2.tune`."""
        mdp2.tune(self.mdp, self.state, path, value, worlds, at)

    def post(self, fn: Callable[[MDP2Env], None]) -> None:
        """Run ``fn(env)`` where the next step starts, before its actions apply. Any thread may call it, such as the
        worker of an :class:`~isaaclab_experimental.mdp2.ExternalTerm` that tunes a reward or updates the task."""
        self._posted.append(fn)

    def checkpoint(self) -> dict[str, torch.Tensor]:
        """Return what a resumed training run continues from, such as the curricula's progress, by name. See
        :func:`~isaaclab_experimental.mdp2.checkpoint`."""
        return mdp2.checkpoint(self.mdp, self.state)

    def restore(self, saved: dict[str, torch.Tensor]) -> None:
        """Continue from a :meth:`checkpoint`, such as when training resumes. See
        :func:`~isaaclab_experimental.mdp2.restore`."""
        mdp2.restore(self.mdp, self.state, saved)
        self.common_step_counter = int(self.state.arrays[mdp2.steps].torch[0])

    def close(self, *, collect: bool = True) -> None:
        """Release the simulation. Without ``collect``, Python collects the garbage later."""
        if not self._is_closed:
            if self._next is not None and self._next.exception() is None:  # Waits for the build
                self._next.result().close()
            # The captured steps reference scene buffers and solver hooks.
            self._runs = self._step_graph = None
            for worker in self._external:
                worker.shutdown()
            for recorder in self.video_recorders:
                recorder.close()
            self.sim.stop()
            self.scene.close()
            del self.state, self.transition, self.scene_data, self.scene
            self.sim.close(collect=collect)
            self._is_closed = True

    def _build_next(self) -> Future[MDP2Env]:
        """Build the environment of the recomposed config on a worker, whose thread has a current stage of its own."""
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mdp2")
        self._next = executor.submit(type(self), self._edit[0])
        executor.shutdown(wait=False)
        return self._next

    @torch.inference_mode(False)
    def _switch(self) -> None:
        """Take over what the environment of the recomposed config built, or raise and stay as is."""
        (_, at), build = self._edit, self._next or self._build_next()
        try:
            new = build.result()
        finally:
            self._edit = self._next = None
        old = copy.copy(self)
        try:
            wp.synchronize_device(self.device)  # The last step may still replay the graphs that closing releases
            self._carry_over(new, at)
            new._posted = self._posted
            self.__dict__.update(new.__dict__)  # Attributes that others set, such as Gym's spec, stay
            # The step's work and the external workers call back into this environment, not the one that built them.
            self._external = mdp2.external_workers(self.mdp, self.state, idle=self._idle, post=self.post)
            self._work = self._step_work()
        except Exception:
            self.__dict__ = old.__dict__
            new.close()
            raise
        old.close(collect=False)  # A collection takes longer than the rest of the switch
        if stage_utils.get_current_stage() is None:  # The old stage was the current one
            stage_utils._context.stage = self.sim.stage

    def _carry_over(self, new: MDP2Env, at: Literal["step", "reset"]) -> None:
        """Write the state of the scene and the MDP to another environment."""
        if at == "step" and (self._budgeted or new._budgeted):
            raise ValueError("With an episode budget, a new config starts a new evaluation: recompose it at a reset.")
        if at == "step" and new.actions.torch.shape != self.actions.torch.shape:
            raise ValueError("The new config changes the width of the actions: recompose it at a reset.")
        old_data, new_data = self.scene_data, new.scene_data
        # On the generated terrain that both scenes have, worlds stay on their ground; on a grid, they move with it.
        old_ground, ground = _generated_terrain(self.scene), _generated_terrain(new.scene)
        old_origins, new_origins = (data.data("scene", "env_origins").torch for data in (old_data, new_data))
        if ground is not None and np.array_equal(ground, old_ground):
            new_origins.copy_(old_origins)
        elif at == "step" and (ground is not None or old_ground is not None):
            raise ValueError(
                "The new config generates another terrain: recompose it at a reset, or keep its config and seed."
            )
        # Assets spawn on the grid of the clone plan, also where a generated terrain has the origins elsewhere.
        spawn_origins = torch.as_tensor(new.sim.get_clone_plan().positions, device=new_origins.device)
        old_assets = {**self.scene.articulations, **self.scene.rigid_objects}
        written = []
        for name, asset in {**new.scene.articulations, **new.scene.rigid_objects}.items():
            # An asset that the new config starts elsewhere starts there.
            carried = name in old_assets and old_assets[name].cfg.init_state == asset.cfg.init_state
            for field in _SCENE_STATE if carried else ():
                if field not in new_data.schema.entities[name].fields:
                    continue
                old_value, value = old_data.data(name, field).torch, new_data.data(name, field).torch
                if field.startswith("joint"):
                    old_joints, joints = old_assets[name].joint_names, asset.joint_names
                    shared = [joint for joint in joints if joint in old_joints]
                    ids = [joints.index(joint) for joint in shared]
                    value[:, ids] = old_value[:, [old_joints.index(joint) for joint in shared]]
                else:
                    value.copy_(old_value)
            origins = old_origins if carried else spawn_origins
            new_data.data(name, "root_link_pose_w").torch[:, :3] += new_origins - origins
            written += [mdp2.FieldSelector(name, field) for field in _SCENE_STATE]
        if new.sim.cfg.gravity == self.sim.cfg.gravity:
            new_data.data("scene", "gravity_w").torch.copy_(old_data.data("scene", "gravity_w").torch)
            written.append(mdp2.FieldSelector("scene", "gravity_w"))
        new_data.commit(new._all_envs.warp, written)
        mdp2.migrate(self.mdp, self.state, new.mdp, new.state, new_scene=True)
        new.common_step_counter = self.common_step_counter

    def _step_or_replay(self, action: torch.Tensor) -> None:
        """Run a control step: eagerly the first time, then as CUDA graphs. Render after it if rendering is on."""
        self._begin_step(action)
        with CAPTURE_LOCK:  # The worker of a recomposed config may capture its sensors
            self._run_step()
            self._end_step()

    def _begin_step(self, action: torch.Tensor) -> None:
        """Take the actions of a control step, on the host."""
        # The posted functions run first: one that updates the task changes the actions that the step takes.
        while self._posted:
            self._posted.popleft()(self)
        if self._edit is not None:
            if self._next is None:
                # Only once this step is captured: a capture would record what the worker launches meanwhile.
                if self._runs is not None or (self._stepped and not self._capturable):
                    self._build_next()
            elif self._edit[1] == "step" and self._next.done():
                self._switch()
        if action.shape != self.actions.torch.shape:
            raise ValueError(f"Expected actions of shape {tuple(self.actions.torch.shape)}, got {tuple(action.shape)}.")
        self.actions.torch.copy_(action)
        # The external terms exchange with their workers on the host, outside the graphs, and may wait for a result.
        for worker in self._external:
            worker.sync(self.actions.torch)

    def _run_step(self, stream: wp.Stream | None = None) -> None:
        """Run the work of a control step. A step that is one CUDA graph replays on ``stream``, if given, without
        waiting for it: the caller orders the stream after the actions and before it reads the step's results."""
        if self._runs is None and self._capturable and self._stepped:
            # The first step loaded every kernel module, so capture records launches without advancing the clock.
            self._runs = self._capture_step()
        if self._runs is None:
            for _, work in self._work:
                work()
        elif self._step_graph is not None:
            wp.capture_launch(self._step_graph, stream=stream)
        else:
            for run in self._runs:
                run()

    def _end_step(self) -> None:
        """Count a control step, and render after it if rendering is on."""
        # The graphs replayed the physics steps, but not their host work, such as counting them.
        if self._runs is not None and self._simulate_capturable:
            self.sim.after_replay(self.cfg.decimation // self._substeps)
        self._stepped = True
        self.common_step_counter += 1

        # Rendering runs on the host, outside the graphs, so at most once per control step, after it: when one of
        # its physics steps reaches the render interval, as in MDP1.
        interval, decimation = self.cfg.sim.render_interval, self.cfg.decimation
        physics_steps = self.common_step_counter * decimation
        if physics_steps // interval > (physics_steps - decimation) // interval and self.sim.needs_visualization_step:
            self.sim.step_visualization()
        for recorder in self.video_recorders:
            recorder.step()

    def _idle(self) -> None:
        """Keep the viewer responsive while an external term waits."""
        if self.sim.needs_visualization_step:
            self.sim.step_visualization()

    def _step_work(self) -> list[tuple[bool, Callable[[], None]]]:
        """Return the work of a control step, in the order of the config's ``step``, each with whether a CUDA graph
        can capture it."""
        transition, launches = self.transition, self.mdp.launches
        evaluate = Call(self.state, transition=transition, observations=transition.observations)
        # The new episodes fill their observation histories.
        observe = Call(self.state, mask=self._resets, observations=transition.observations)
        rendering = [(self._render_capturable, self._render)] if self._cameras else []
        work = []
        for item in self.cfg.step:
            if item is Step.PHYSICS:
                work.append((self._simulate_capturable, self._simulate))
            elif item is Step.EVALUATE:
                # The final observations see the cameras before the resets, which costs a second render.
                work += rendering if self.final_observations else []
                work += [(launch.capturable, functools.partial(launch, evaluate)) for launch in launches.evaluate]
                work.append((True, self._after_evaluate))
            elif item is Step.RESET:
                work += self._reset_work(self._resets)
            elif item is Step.RENDER:
                work += rendering
            elif item is Step.OBSERVE:
                work += [(launch.capturable, functools.partial(launch, observe)) for launch in launches.observe]
            else:
                work.append(self._stage_work(item))
        return work

    @property
    def _simulate_capturable(self) -> bool:
        """Whether a graph can capture :meth:`_simulate`: the physics, and the actions applied before it."""
        return self._physics_capturable and mdp2.actions_capturable(self.mdp)

    def _reset_work(self, mask: ProxyArray) -> list[tuple[bool, Callable[[], None]]]:
        """Return the work of resetting the masked worlds, in the order of the config's ``reset_step``."""
        commit = functools.partial(self.scene_data.commit, mask.warp)
        reset = Call(self.state, mask=mask, commit=commit)
        work = []
        for item in self.cfg.reset_step:
            if item is ResetStep.EVENTS:
                work.append((self._reset_capturable, functools.partial(self._reset_scene, mask)))
                work += [(launch.capturable, functools.partial(launch, reset)) for launch in self.mdp.launches.reset]
            elif item is ResetStep.COMMIT:
                work.append((self._scene_capturable, functools.partial(self._commit, mask)))
            else:
                work.append(self._stage_work(item))
        return work

    def _stage_work(self, stage: Stage) -> tuple[bool, Callable[[], None]]:
        """Return a stage bound to the environment, followed by the simulation's forward, which passes model and state
        changes that it made through the assets to the solver. Inside a graph, forward records nothing when there are
        none."""
        return stage.capturable, functools.partial(self._run_stage, stage.fn)

    def _run_stage(self, fn: Callable[[MDP2Env], None]) -> None:
        fn(self)
        self.sim.forward()

    def _capture_step(self) -> list[Callable[[], None]]:
        """Capture each run of capturable work of a step as one graph, and bind the other work between them."""
        runs = self.scene_data.capture(self._work, self._pool)
        graphs = [run.args[0] for run in runs if isinstance(run, functools.partial) and run.func is wp.capture_launch]
        self.num_graphs += len(graphs)
        if len(runs) == len(graphs) == 1:
            self._step_graph = graphs[0]
        return runs

    def _transition(self, mdp: mdp2.MDP) -> mdp2.Transition:
        """Return the buffers that the steps of an MDP write their results into, or raise if it does not fit them."""
        return mdp.transition()

    def _after_evaluate(self) -> None:
        """Read the step's results before the worlds that ended are reset. Part of the captured step."""

    def step_buffers(self) -> dict[str, torch.Tensor]:
        """Return, by name, the buffers beyond the MDP's that the captured step writes, which
        :attr:`~MDP2EnvCfg.verify_capture` compares."""
        return {}

    def _simulate(self) -> None:
        """Apply the actions and step the physics ``decimation`` times."""
        # Actions apply before every physics step, as in MDP1, so targets relative to the joint state follow it,
        # unless they apply once per control step.
        mdp2.process_actions(self.mdp, self.state, self.actions)
        self.scene_data.simulate(functools.partial(mdp2.apply_actions, self.mdp, self.state, self.actions))

    def _render(self) -> None:
        """Render every camera in every world. Part of the captured step."""
        if not self._cameras:
            return
        if all(camera.supports_batch_update for camera in self._cameras):
            SensorBase.update_batch(self._cameras, self.step_dt)
            return
        for camera in self._cameras:
            camera.update(self.step_dt, force_recompute=True)

    def _views(self, buffers: dict[str, ProxyArray]) -> VecEnvObs:
        """Return Torch views of observation buffers, grouped: a tensor per group, in its shape, or a dict of term
        tensors."""
        observations: VecEnvObs = {}
        for buffer, values in buffers.items():
            shape = self.mdp.observation_layouts[buffer][0]
            if "/" not in buffer:
                observations[buffer] = values.torch.view(values.shape[0], *shape)
                continue
            group, term = buffer.split("/")
            observations.setdefault(group, {})[term] = values.torch.view(values.shape[0], *shape)
        return observations

    def _commit(self, mask: ProxyArray) -> None:
        """Commit the writes of the reset events since their last commit in the masked worlds, and of the interval
        events of the last step in the worlds where they ran. Part of the captured step."""
        if self._event_worlds is None:
            self.scene_data.commit(mask.warp, self.mdp.final_reset_writes)
            return
        torch.logical_or(mask.torch, self._event_worlds.torch, out=self._commit_mask.torch)
        self.scene_data.commit(self._commit_mask.warp, self.mdp.final_reset_writes | self.mdp.step_writes)

    def _reset_scene(self, mask: ProxyArray) -> None:
        """Reset the assets and sensors of the masked worlds, before the MDP's reset events."""
        self.scene_data.reset(mask.warp)


def _generated_terrain(scene: InteractiveScene) -> np.ndarray | None:
    """Return the vertices [m] of a scene's generated terrain, or None if it has none."""
    if scene.terrain is None or scene.terrain.cfg.terrain_type != "generator":
        return None
    mesh = UsdGeom.Mesh(scene.sim.stage.GetPrimAtPath(f"{scene.terrain.terrain_prim_paths[0]}/mesh"))
    return np.asarray(mesh.GetPointsAttr().Get())


def _recorded_cameras(recorders: Sequence[Any]) -> list[str]:
    """Return the names of the scene cameras that video recorders record."""
    names = []
    for recorder in recorders:
        if isinstance(recorder.source, ImageViewCfg):
            names += [recorder.source.source] if isinstance(recorder.source.source, str) else []
            continue
        kind, name, _ = parse_video_source(recorder.source)
        names += [name] if kind == "sensor" else []
    return names


def _without_renderer_graphs(scene_cfg: Any) -> dict[str, CameraCfg]:
    """Return the scene's Newton cameras with renderers that do not capture graphs of their own.

    The step's CUDA graph already holds the renders. With several cameras, the graph that the renderer captures per
    camera goes stale once the scene allocates more memory, and renders black images.
    """
    return {
        name: dataclasses.replace(camera, renderer_cfg=dataclasses.replace(camera.renderer_cfg, use_cuda_graph=False))
        for name, camera in scene_cfg.__dict__.items()
        if isinstance(camera, CameraCfg) and isinstance(camera.renderer_cfg, NewtonWarpRendererCfg)
    }


def _check_step(cfg: MDP2EnvCfg) -> None:
    """Raise if the config's step or reset step leaves out, repeats, or reorders its built-in work. Rendering may be
    left out."""
    orders = (
        (
            "step",
            cfg.step,
            list(Step),
            "evaluation reads the state that the physics reached, the reset restarts the worlds that it ended, and the"
            " observations see the new episodes",
        ),
        (
            "reset_step",
            cfg.reset_step,
            list(ResetStep),
            "the commit passes the writes of the reset events to the simulation",
        ),
    )
    for name, items, order, reason in orders:
        builtin = [item for item in items if not isinstance(item, Stage)]
        required = [item for item in order if item is not Step.RENDER]
        if builtin != [item for item in order if item in builtin] or not set(required) <= set(builtin):
            optional = " and Step.RENDER optional" if name == "step" else ""
            raise ValueError(
                f"MDP2EnvCfg.{name} must hold {', '.join(map(str, order))} once each, in this order, with stages"
                f" anywhere between them{optional}, got {[str(item) for item in builtin]}: {reason}."
            )


class MDP2RLEnv(MDP2Env, gym.Env):
    """A Gym environment driven by an MDP2 task, like a :class:`~isaaclab.envs.ManagerBasedRLEnv` without managers.

    :meth:`step` returns copies of the observations after resets, and the rewards and the terminated and truncated
    flags of the step as Torch views of buffers that the next step overwrites. A world is truncated only if it did not
    terminate. ``extras["log"]`` holds, per term, the average over worlds of their last finished episode: the reward
    sum per second, whether the term ended it, and the value that each recorded quantity had at its end, as copies
    of the step's values. A logger reads their means over its iteration with :meth:`read_logs`, and
    the images of :attr:`~MDP2RLEnvCfg.images` with :meth:`read_images`. With
    :attr:`~MDP2RLEnvCfg.compute_final_obs`, ``extras["final_obs"]`` holds the observations that the worlds that
    ended had before their reset, also as views; only the rows of the worlds that ended are of this step.

    For evaluation over a fixed number of steps, set ``cfg.record_step_results = True`` before creating the
    environment. Read completed episodes and repeating events after each step, before the next step replaces them::

        obs, _ = env.reset()
        for _ in range(num_steps):
            obs, *_ = env.step(policy(obs))
            records = env.completed_episode_records()
            events = env.step_events()
    """

    is_vector_env: ClassVar[bool] = True
    diagnostics: ClassVar[bool] = True
    metadata: ClassVar[dict[str, Any]] = {"render_modes": [None]}

    cfg: MDP2RLEnvCfg

    def __init__(self, cfg: MDP2RLEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        self.final_observations = cfg.compute_final_obs
        self._budgeted = cfg.episode_budget is not None
        self._episode_rewards: torch.Tensor | None = None  # Set by _bind
        super().__init__(cfg)
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": 1 / self.step_dt}
        self.obs_buf: VecEnvObs = {}
        # Per-world indices survive a task update that continues the current episodes.
        self._episode_index: torch.Tensor | None = None
        if self._budgeted or cfg.record_step_results:
            self._episode_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._bind()
        self._images = {tag: self._camera_image(view) for tag, view in cfg.images.items()}
        self._image_step = -cfg.image_interval  # The control step of the last images, so that the first read renders

    def _bind(self) -> None:
        """Bind the spaces, the final observations, and the episode statistics to the MDP."""
        cfg = self.cfg
        if cfg.compute_final_obs:
            self.extras["final_obs"] = self._views(self.transition.final_observations)
        spaces: dict[str, Any] = {}
        for buffer, (shape, dtype) in self.mdp.observation_layouts.items():
            numpy_dtype = np.dtype(wp.dtype_to_numpy(dtype))
            if numpy_dtype == np.bool_:
                space = gym.spaces.Box(low=0, high=1, shape=shape, dtype=np.bool_)
            elif np.issubdtype(numpy_dtype, np.floating):
                space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=shape, dtype=numpy_dtype)
            else:
                info = np.iinfo(numpy_dtype)
                space = gym.spaces.Box(low=info.min, high=info.max, shape=shape, dtype=numpy_dtype)
            if "/" in buffer:
                group, term = buffer.split("/")
                spaces.setdefault(group, {})[term] = space
            else:
                spaces[buffer] = space
        self.single_observation_space = gym.spaces.Dict(
            {group: gym.spaces.Dict(space) if isinstance(space, dict) else space for group, space in spaces.items()}
        )
        self.single_action_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.mdp.action_dim,))
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.action_space = gym.vector.utils.batch_space(self.single_action_space, self.num_envs)

        self._reward_names = [op.name.split(".", 1)[1] for op in self.mdp.ops[mdp2.Phase.REWARDS]]
        self._termination_names = [op.name.split(".", 1)[1] for op in self.mdp.ops[mdp2.Phase.TERMINATIONS]]
        # The time limit is not an op: whether it ended the last episode of each world is logged under its name.
        self._time_limit = _time_limit_name(cfg.task.to_task_cfg())
        if self._budgeted or cfg.record_step_results:
            self._init_episode_records(cfg.episode_budget)
        self._bind_logs()

    def _bind_logs(self) -> None:
        """Generate the kernel that sums the term rewards of each world's episode and, where it ended, keeps the logged
        values of the episode, scaled so that their sum over the worlds is the log: the reward sum per second and
        whether each termination ended it, averaged over the worlds where the term runs, the value of each recorded
        quantity, and whether each task with a completion was done, averaged over the worlds that ran the task."""
        n, device, transition = self.num_envs, self.device, self.transition
        code = Fusion("mdp2_episode_log", n, device)
        # The episodes that go on after a task update keep the sums of the rewards that both tasks have.
        # Both buffers hold a row per column and a column per world, so that the kernel writes and the sum over the
        # worlds reads contiguous memory.
        previous = {} if self._episode_rewards is None else dict(zip(self._summed, self._episode_rewards))
        self._summed = list(self._reward_names)
        self._episode_rewards = torch.zeros(len(self._summed), n, device=device)
        for row, name in enumerate(self._summed):
            if name in previous:
                self._episode_rewards[row] = previous[name]

        def argument(tensor: torch.Tensor | ProxyArray, annotation: Any) -> str:
            array = tensor.warp if isinstance(tensor, ProxyArray) else wp.from_torch(tensor, dtype=annotation.dtype)
            self._log_arrays.append(array)
            return code.argument(id(array), annotation, lambda call: array)

        def share(worlds: Sequence[int] | None) -> float:
            return 1.0 / (n if worlds is None else len(worlds))

        def member(worlds: Sequence[int] | None) -> str:
            """The condition that a world is one of ``worlds``, true if None."""
            if worlds is None:
                return "True"
            mask = torch.zeros(n, dtype=torch.bool, device=device)
            mask[list(worlds)] = True
            return f"{argument(mask, wp.array(dtype=wp.bool))}[world]"

        self._log_arrays: list[wp.array] = []  # The kernel's arguments, kept alive with their Torch tensors
        names: list[str] = []
        columns: list[str] = []  # The statement that keeps each column where an episode ended
        # Rewards: their sums, also where the episodes go on.
        rewards = self.mdp.ops[mdp2.Phase.REWARDS]
        summed: list[str] = []  # Adds the step's reward to the sum
        restarted: list[str] = []  # Restarts the sum where the episode ended
        if rewards:
            terms = argument(transition.reward_terms, wp.array2d(dtype=wp.float32))
            sums = argument(self._episode_rewards, wp.array2d(dtype=wp.float32))
            if math.isfinite(self.max_episode_length):
                seconds = repr(float(self.max_episode_length_s))
            else:  # Without a time limit, per second of the episode itself
                length = argument(self.state.episode_length, wp.array(dtype=self.state.episode_length.warp.dtype))
                seconds = f"(float({length}[world]) * {float(self.step_dt)!r})"
            for k, op in enumerate(rewards):
                names.append(f"Episode_Reward/{self._reward_names[k]}")
                summed.append(f"{sums}[{k}, world] = {sums}[{k}, world] + {terms}[world, {k}]")
                restarted.append(f"    {sums}[{k}, world] = 0.0")
                columns.append(f"{sums}[{k}, world] * {share(op.worlds)!r} / {seconds}")
        terminations = self.mdp.ops[mdp2.Phase.TERMINATIONS]
        if terminations:
            flags = argument(transition.termination_terms, wp.array2d(dtype=wp.bool))
            for k, op in enumerate(terminations):
                names.append(f"Episode_Termination/{self._termination_names[k]}")
                columns.append(f"wp.where({flags}[world, {k}], {share(op.worlds)!r}, 0.0)")
        if self._time_limit is not None:
            length = argument(self.state.episode_length, wp.array(dtype=self.state.episode_length.warp.dtype))
            # Preserve existing log tags unless the short name would hide another termination.
            name = self._time_limit.rsplit(".", 1)[-1]
            names.append(f"Episode_Termination/{self._time_limit if name in self._termination_names else name}")
            columns.append(f"wp.where({length}[world] >= {int(self.max_episode_length)}, {share(None)!r}, 0.0)")
        # Recorded quantities, averaged over the worlds that compute them.
        for op in self.mdp.ops[mdp2.Phase.QUANTITIES]:
            if op.record:
                value = self.state.arrays[op.writes[0]]
                array = argument(value, wp.array(dtype=value.warp.dtype))
                names.append(op.record)
                columns.append(f"wp.where({member(op.worlds)}, float({array}[world]) * {share(op.worlds)!r}, 0.0)")
        # Progress, over the last finished episodes of the worlds that have each task, for a task of a choice of those
        # that drew it: a second column counts those episodes, so worlds that finished none do not count.
        paths = list(dict.fromkeys(path for tree in self.mdp.tasks for path in sorted(tree.completes)))
        drawn = {node.path for tree in self.mdp.tasks for node in tree.nodes if tree.drawn(node)}
        ratios: list[tuple[int, int]] = []  # Columns of the tasks: (done, ran)
        for path in paths:
            worlds = [w for tree in self.mdp.tasks if path in tree.completes for w in tree.worlds]
            worlds = None if len(worlds) == n else worlds
            done = argument(self.state.arrays[mdp2.progress_field(path, "done")], wp.array(dtype=wp.bool))
            names.append(f"Progress/{path or 'task'}")
            ran = member(worlds)
            if path in drawn:
                active = argument(self.state.arrays[mdp2.progress_field(path, "active")], wp.array(dtype=wp.bool))
                ran = f"({ran} and {active}[world])"
            columns.append(f"wp.where({ran} and {done}[world], 1.0, 0.0)")
            ratios.append((len(columns) - 1, len(columns)))
            columns.append(f"wp.where({ran}, 1.0, 0.0)")

        self._last_episodes = torch.zeros(len(columns), n, device=device)
        # The sums of the columns over the worlds, which the logs copy, and their sums over the steps since read_logs
        self._log_values = torch.zeros(len(columns), device=device)
        self._log_sums = torch.zeros(len(columns), device=device)
        self._log_steps = 0
        logged = list(range(len(columns)))
        self._log_ratios = None
        if ratios:
            done, ran = zip(*ratios)
            logged = [k for k in logged if k not in ran]
            self._log_ratios = tuple(torch.tensor(k, device=device) for k in (done, ran))
        self._logged = dict(zip(names, logged))
        if columns:
            ended = self._ended if self.cfg.episode_budget is not None else transition.done
            last = argument(self._last_episodes, wp.array2d(dtype=wp.float32))
            code.world(
                *summed,
                f"if {argument(ended, wp.array(dtype=wp.bool))}[world]:",
                *(f"    {last}[{k}, world] = {column}" for k, column in enumerate(columns)),
                *restarted,
            )
        history = self._budgeted and self.cfg.record_episode_events
        if (history or self.cfg.record_step_results) and self._event_paths:
            length = argument(self.state.episode_length, wp.array(dtype=self.state.episode_length.warp.dtype))
            if self._budgeted:
                ended = argument(self._ended, wp.array(dtype=wp.bool))
                active = argument(self._active, wp.array(dtype=wp.bool))
            if history:
                episode = argument(self._episode_index, wp.array(dtype=wp.int64))
                events = argument(self._events, wp.array3d(dtype=wp.int32))
                totals = argument(self._num_events, wp.array(dtype=wp.int32))
            lines = []
            for k, path in enumerate(self._event_paths):
                occurred = argument(self.state.arrays[mdp2.progress_field(path, "occurred")], wp.array(dtype=wp.bool))
                fired = f"{occurred}[world]"
                if self._budgeted:
                    # Include the last event of a world that just finished, but none while it is idle.
                    fired = f"({ended}[world] or {active}[world]) and {fired}"
                if self.cfg.record_step_results:
                    steps = argument(self._step_events[path or "task"], wp.array(dtype=wp.int32))
                    lines.append(f"{steps}[world] = wp.where({fired}, {length}[world], 0)")
                if not history:
                    continue
                lines += [
                    f"if {fired}:",
                    f"    row{k} = wp.atomic_add({totals}, {k}, 1)",
                    f"    {events}[{k}, row{k}, 0] = world",
                    # The budget counted the episodes that ended this step already.
                    f"    {events}[{k}, row{k}, 1] = int({episode}[world]) - wp.where({ended}[world], 1, 0)",
                    f"    {events}[{k}, row{k}, 2] = int({length}[world])",
                ]
            code.world(*lines)
        self._log_kernels = code.steps()
        self.extras["log"] = {name: self._log_values[k].clone() for name, k in self._logged.items()}

    @property
    def max_episode_length(self) -> int | float:
        """Control steps until a time-out, from the task's time limit."""
        return self.mdp.max_episode_length or math.inf

    @property
    def max_episode_length_s(self) -> float:
        return self.max_episode_length * self.step_dt

    @property
    def episode_length_buf(self) -> torch.Tensor:
        """Control steps since each world's last reset."""
        return self.state.episode_length.torch

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        # Copy in place: captured graphs hold the buffer's address.
        self.state.episode_length.torch.copy_(value)

    @property
    def active_episode_mask(self) -> torch.Tensor:
        """Worlds that need actions on the next step, a live boolean view [num_envs].

        Without an episode budget all worlds remain active. A world that finished its final episode is inactive
        even though its last transition still reports that it ended.
        """
        return self._active if self._budgeted else self._all_envs.torch

    @property
    def episode_reset_mask(self) -> torch.Tensor:
        """Worlds that started another episode on the last step, a live boolean view [num_envs]."""
        return self._resets.torch

    @property
    def episode_index(self) -> torch.Tensor:
        """Zero-based episode index in each world for the next action, a live integer view [num_envs].

        Counts episodes completed since reset, including in worlds now inactive. Independent of the global
        episode numbers used by episode streams. Requires an episode budget or ``record_step_results``.
        """
        if self._episode_index is None:
            raise RuntimeError("Set 'episode_budget' or 'record_step_results' to track episode indices.")
        return self._episode_index

    @property
    def step_episode_index(self) -> torch.Tensor:
        """Per-world indices [num_envs] of the episodes that produced the last transition, before automatic resets."""
        return self.episode_index - self.transition.done.torch.long()

    @property
    def episodes_completed(self) -> int:
        """Episodes that ended since reset, with an episode budget or ``record_step_results``. Waits for the device."""
        return int(self._completed.item()) if self._budgeted else int(self.episode_index.sum().item())

    @staticmethod
    def seed(seed: int = -1) -> int:
        return configure_seed(seed)

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[VecEnvObs, dict]:
        """Reset every world and return copies of their observations."""
        super().reset(seed, options)
        self._episode_rewards.zero_()
        self._resets.torch.zero_()
        if self._episode_index is not None:
            self._episode_index.zero_()
            for steps in self._step_events.values():
                steps.zero_()
        if self.cfg.episode_budget is not None:
            self._restart_episode_budget()

        # Learners keep the observations across the next step, which overwrites the buffers.
        self.obs_buf = _clone(self.observations)
        return self.obs_buf, self.extras

    def step(self, action: torch.Tensor) -> VecEnvStepReturn:
        """Apply the actions, step the physics, evaluate the MDP, reset the worlds that ended, and observe."""
        self._step_or_replay(action)
        # Copies, as learners may keep the logs of each step, and the next step overwrites the values.
        values = self._log_values.clone()
        self.extras["log"] = {name: values[k] for name, k in self._logged.items()}
        self.obs_buf = _clone(self.observations)

        transition = self.transition
        return (
            self.obs_buf,
            transition.rewards.torch,
            transition.terminated.torch,
            transition.truncated.torch,
            self.extras,
        )

    def _carry_over(self, new: MDP2RLEnv, at: Literal["step", "reset"]) -> None:
        super()._carry_over(new, at)
        for row, name in enumerate(new._summed):
            if name in self._summed:
                new._episode_rewards[row] = self._episode_rewards[self._summed.index(name)]
        if at == "step" and self._episode_index is not None and new._episode_index is not None:
            new._episode_index.copy_(self._episode_index)

    def _end_step(self) -> None:
        super()._end_step()
        self._log_steps += 1  # The steps that read_logs averages over, also of a group that MDP2SplitEnv steps

    def read_logs(self) -> dict[str, torch.Tensor]:
        """Return the mean of each value of ``extras["log"]`` over the steps since the last call, or its value if no
        step ran, and restart the means: for a logger that records once per training iteration."""
        values = self._log_sums / self._log_steps if self._log_steps else self._log_values.clone()
        self._log_sums.zero_()
        self._log_steps = 0
        return {name: values[k] for name, k in self._logged.items()}

    def read_images(self) -> dict[str, torch.Tensor]:
        """Render the images of :attr:`~MDP2RLEnvCfg.images`, as ``uint8`` ``(height, width, 3)`` tensors by tag, if
        ``image_interval`` control steps passed since they last rendered, and return none otherwise."""
        if not self._images or self.common_step_counter - self._image_step < self.cfg.image_interval:
            return {}
        self._image_step = self.common_step_counter
        images = {}
        for tag, (camera, image_view) in self._images.items():
            if camera not in self._cameras:  # The step does not render it
                camera.update(self.step_dt, force_recompute=True)
            images[tag] = wp.to_torch(image_view.read(self.sim.get_physics_step_count()))[..., :3]
        return images

    def _camera_image(self, view: ImageViewCfg) -> tuple[Camera, Any]:
        """Return a scene camera and the image view that composes the tiles of its worlds."""
        camera = self.scene.sensors.get(view.source) if isinstance(view.source, str) else None
        if not isinstance(camera, Camera):
            raise ValueError(f"Image views read scene cameras; {view.source!r} is not one.")
        return camera, self.sim.get_or_create_backend(view, camera=camera)

    def episode_records(self) -> dict[str, torch.Tensor]:
        """Return a row per completed episode, with an episode budget, as columns by name, in the order they ended.

        The columns are ``world``, ``episode`` (its index among the world's episodes), ``length`` (control steps),
        ``terminated`` and ``truncated``, the value at the end of each recorded quantity, whether each termination
        ended it, as ``termination/<name>``, and, for each task with a completion, the episode step at which it was
        done (-1 if it was not) as ``progress/<path>``, the task's score as ``progress/score``, how often each task that
        repeats was done as ``progress/<path>/count``, for a task with tunable values, the tunings its world had
        applied as ``revision``, and, with episode streams, the episode's number in the order episodes started, which
        its random values follow, as ``episode_number``: rows of runs with any number of worlds join on it. Rows of
        episodes that ended in the same step are ordered by world. Waits for the device.

        Reset events add the state that they name in ``record_state``. Each column has shape
        ``(episodes_completed,)``, or ``(episodes_completed, width)`` for a recorded vector.

        With ``record_step_results``, the columns also include the time limit as ``termination/<name>``,
        subtask scores as ``progress/<path>/score``, whether each subtask was active on the final step as
        ``progress/<path>/active``, and consecutive steps toward multi-step holds as
        ``progress/<path>/streak``. Except for the computed time limit, columns are views into the history.
        Clone them before writing or keeping them across resets.
        """
        if not self._budgeted:
            raise RuntimeError("Set 'episode_budget' for episode history or use completed_episode_records() per step.")
        return self._episode_columns(self._records[: self.episodes_completed])

    def completed_episode_records(self) -> dict[str, torch.Tensor]:
        """Return only the episodes that finished on the last step, in world order. Waits for the device.

        Each column described in :meth:`episode_records` has one row per completion and is empty after
        reset or a step with no completions. With a budget, the same history views are returned. Without
        a budget, enable ``record_step_results`` and read after each step. The returned tensors are copies.
        """
        if self._budgeted:
            end = self.episodes_completed
            rows = self._records[end - int(self._ended.sum().item()) : end]
        elif self.cfg.record_step_results:
            rows = self._records[self.transition.done.torch]
        else:
            raise RuntimeError("Set 'episode_budget' or 'record_step_results' to read completed episodes.")
        return self._episode_columns(rows)

    def step_events(self) -> dict[str, torch.Tensor]:
        """Return the episode step of each repeating task's occurrence on the last step, zero where it did not occur.

        Each task path maps to a live integer tensor [num_envs]. Read it with :attr:`step_episode_index` to
        identify the episode, including on its last step. Enable ``record_step_results``. No time limit or
        event history is required.
        """
        if not self.cfg.record_step_results:
            raise RuntimeError("Set 'record_step_results' to read repeating events from the last step.")
        return self._step_events.copy()

    def episode_events(self) -> dict[str, dict[str, torch.Tensor]]:
        """Return, for each task that repeats, a row per time it was done in an episode of the budget, as columns by
        name: ``world``, ``episode`` and ``step``. Rows of completed episodes join their rows of :meth:`episode_records`
        on ``world`` and ``episode``; episodes that still run have rows but no record yet. Rows are ordered by world,
        episode, then step. Needs ``record_episode_events``. Waits for the device.
        """
        if not self._budgeted or self._events is None:
            raise RuntimeError("Set 'record_episode_events' to record the times that repeating tasks are done.")
        events = {}
        for k, path in enumerate(self._event_paths):
            rows = self._events[k, : int(self._num_events[k])].long()
            # The rows of one step land in any order.
            key = (rows[:, 0] * (self._budget + 1) + rows[:, 1]) * (self._events.shape[1] + 1) + rows[:, 2]
            rows = rows[key.argsort()]
            events[path or "task"] = {name: rows[:, j] for j, name in enumerate(("world", "episode", "step"))}
        return events

    def _episode_columns(self, rows: torch.Tensor) -> dict[str, torch.Tensor]:
        """Report the time limit under its configured name, just like the other termination terms."""
        columns, start = {}, 0
        for name, values in self._record_columns.items():
            width = values.shape[1] if values.ndim == 2 else 1
            columns[name] = rows[:, start : start + width] if values.ndim == 2 else rows[:, start]
            start += width
        if self.cfg.record_step_results and self._time_limit is not None:
            # A termination on the last allowed step takes precedence over truncation.
            expired = columns["truncated"].bool() & (columns["length"] >= self.max_episode_length)
            columns[f"termination/{self._time_limit}"] = expired.double()
        return columns

    def _init_episode_records(self, budget: int | None) -> None:
        """Bind terminal values once for both full history and last-step recording."""
        device = self.device
        if budget is not None:
            self._budget = budget
            self._started = torch.zeros((), dtype=torch.long, device=device)
            self._completed = torch.zeros((), dtype=torch.long, device=device)
            self._active = torch.zeros(self.num_envs, dtype=torch.bool, device=device)
            self._ended = torch.zeros_like(self._active)
        self._worlds = torch.arange(self.num_envs, device=device)
        columns = {
            "world": self._worlds,
            "episode": self.episode_index,
            "length": self.state.episode_length.torch,
            "terminated": self.transition.terminated.torch,
            "truncated": self.transition.truncated.torch,
        }
        for op in self.mdp.ops[mdp2.Phase.QUANTITIES]:
            if op.record:
                columns[op.name.split(".", 1)[1]] = self.state.arrays[op.writes[0]].torch
        for name, term in zip(self._termination_names, self.transition.termination_terms.torch.unbind(1)):
            columns[f"termination/{name}"] = term
        completes = list(dict.fromkeys(path for tree in self.mdp.tasks for path in sorted(tree.completes)))
        for path in completes:
            columns[f"progress/{path or 'task'}"] = self.state.arrays[mdp2.progress_field(path, "done_at")].torch
        if "" in completes:  # Not for a task whose only completions are tracked
            columns["progress/score"] = self.state.arrays[mdp2.progress_field("", "score")].torch
        repeats = list(dict.fromkeys(node.path for tree in self.mdp.tasks for node in tree.nodes if node.repeat))
        for path in repeats:
            columns[f"progress/{path or 'task'}/count"] = self.state.arrays[mdp2.progress_field(path, "count")].torch
        self._step_events = {}
        if self.cfg.record_step_results:
            for path in completes:
                if path:
                    columns[f"progress/{path}/score"] = self.state.arrays[mdp2.progress_field(path, "score")].torch
                    columns[f"progress/{path}/active"] = self.state.arrays[mdp2.progress_field(path, "active")].torch
            holds = dict.fromkeys(
                node.path for tree in self.mdp.tasks for node in tree.nodes if node.done is not None and node.hold > 1
            )
            for path in holds:
                columns[f"progress/{path or 'task'}/streak"] = self.state.arrays[
                    mdp2.progress_field(path, "streak")
                ].torch
            for path in repeats:
                self._step_events[path or "task"] = torch.zeros_like(self.state.episode_length.torch)
        # A task that repeats is done at most once per step, so its rows fit the steps of the budget.
        self._event_paths = repeats
        self._events = self._num_events = None
        if budget is not None and self.cfg.record_episode_events:
            if not math.isfinite(self.max_episode_length):
                raise ValueError("'record_episode_events' needs a time limit, which bounds the rows.")
            capacity = budget * int(self.max_episode_length)
            self._events = torch.empty(len(repeats), capacity, 3, dtype=torch.int32, device=device)
            self._num_events = torch.zeros(len(repeats), dtype=torch.int32, device=device)
        if self.state.revision is not None:
            columns["revision"] = self.state.revision.torch
        if self.state.episode_number is not None:  # Recorded before the reset renumbers the world
            columns["episode_number"] = self.state.episode_number.torch
        for name, selector in self.mdp.recorded_state.items():
            columns[name] = self.state.arrays[selector].torch
        self._record_columns = columns
        # Double precision holds episode numbers exactly, beyond the 2**24 that single precision does.
        # History has one spare row for worlds that did not end. Streaming reuses one row per world.
        capacity = self.num_envs if budget is None else budget + 1
        width = sum(values.shape[1] if values.ndim == 2 else 1 for values in columns.values())
        self._records = torch.zeros(capacity, width, dtype=torch.float64, device=device)

    def _restart_episode_budget(self) -> None:
        """Start the first episodes of the budget, in the first worlds."""
        self._started.fill_(min(self._budget, self.num_envs))
        self._completed.zero_()
        self._ended.zero_()
        self.transition.done.torch.zero_()
        if self._num_events is not None:
            self._num_events.zero_()
        torch.lt(self._worlds, self._budget, out=self._active)

    def _episode_values(self, out: torch.Tensor | None = None) -> torch.Tensor:
        """Read each world's row before reset overwrites the quantities and task progress."""
        columns = [values.double().reshape(self.num_envs, -1) for values in self._record_columns.values()]
        return torch.cat(columns, dim=1, out=out)

    def _spend_episode_budget(self) -> None:
        """Record the episodes of active worlds that ended, and restart only as many as the budget has left.

        Worlds that do not restart become inactive: they keep stepping, but their episodes no longer end or reset.
        ``done`` stays whether an active world's episode ended; the worlds to reset are those that restart. Part of the
        captured step, so it works on device tensors only.
        """
        transition, ended = self.transition, self._ended
        torch.logical_and(transition.done.torch, self._active, out=ended)
        rank = torch.cumsum(ended, dim=0)  # 1 for the first world that ended, and so on

        # Rows of the ended episodes, in world order after those of earlier steps; the others write the spare row.
        rows = torch.where(ended, self._completed + rank - 1, self._budget)
        self._records.index_copy_(0, rows, self._episode_values())
        self._completed.add_(rank[-1])
        self._episode_index.add_(ended)

        restarted = ended & (self._started + rank <= self._budget)
        self._started.add_(restarted.sum())
        self._active.logical_and_(~ended | restarted)
        # Only the worlds that restart are reset; the others report their episode once.
        reported = ended | self._active
        transition.terminated.torch.logical_and_(reported)
        transition.truncated.torch.logical_and_(reported)
        transition.done.torch.logical_and_(reported)
        self._resets.torch.copy_(restarted)

    def _after_evaluate(self) -> None:
        """Spend the episode budget, keep the logged values of the episodes that ended, before their reset, and update
        the logs."""
        if self.cfg.episode_budget is not None:
            self._spend_episode_budget()
        elif self.cfg.record_step_results:
            # Compact on read so the captured step never has to wait for the number of completions.
            self._episode_values(out=self._records)
            self._episode_index.add_(self.transition.done.torch)
        for kernel in self._log_kernels:
            kernel(None)
        torch.sum(self._last_episodes, dim=1, out=self._log_values)
        if self._log_ratios is not None:
            done, ran = self._log_ratios
            self._log_values.index_copy_(0, done, self._log_values[done] / self._log_values[ran].clamp(min=1.0))
        self._log_sums.add_(self._log_values)

    def step_buffers(self) -> dict[str, torch.Tensor]:
        buffers = {
            "episode_rewards": self._episode_rewards,
            "last_episodes": self._last_episodes,
            "log_values": self._log_values,
            "log_sums": self._log_sums,
        }
        if self.cfg.record_step_results:
            buffers["episode_index"] = self.episode_index
            buffers.update({f"step_events/{path}": steps for path, steps in self._step_events.items()})
            if not self._budgeted:
                buffers["step_records"] = self._records
        return buffers


def _time_limit_name(task: mdp2.TaskCfg) -> str | None:
    """Follow the builder's termination names, including the shared names of tasks in a split."""
    for name, term in task.terminations.items():
        if isinstance(term, mdp2.TimeLimit):
            return name
    for name, child in task.subtasks.items():
        limit = _time_limit_name(child)
        if limit is not None:
            return limit if task.mode is mdp2.TaskMode.SPLIT else f"{name}.{limit}"
    return None


def _clone(observations: VecEnvObs) -> VecEnvObs:
    """Copy observations, also the term tensors of groups that are not concatenated."""
    return {
        group: {term: values.clone() for term, values in value.items()} if isinstance(value, dict) else value.clone()
        for group, value in observations.items()
    }
