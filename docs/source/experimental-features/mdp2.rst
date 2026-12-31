.. _mdp2:

MDP2: Compiled MDPs
===================

.. note::

   MDP2 lives in ``isaaclab_experimental.mdp2``, and its tasks in ``isaaclab_tasks_experimental.mdp2``. It is an
   experimental feature: expect its API to change.

MDP2 describes a task's MDP (actions, observations, rewards, terminations, commands, events, and quantities) as
configuration, and compiles it into a few kernels per step. With the Warp backend, a whole environment step, physics
included, replays as one CUDA graph. :class:`~isaaclab_experimental.envs.MDP2RLEnv` runs an MDP2 task on Newton or OvPhysX with
the Gym interface of :class:`~isaaclab.envs.ManagerBasedRLEnv`, so the RL wrappers work unchanged. MDP2 tasks do not
import Isaac Sim.


Quick Start
-----------

The tasks ``Isaac-Cartpole-MDP2``, ``Isaac-Velocity-Flat-UnitreeGo2-MDP2``,
``Isaac-Velocity-Flat-WalkStand-UnitreeGo2-MDP2``, ``Isaac-Lift-KukaAllegro-MDP2``, and ``Isaac-Lift-Franka-MDP2``
train with RSL-RL:

.. code-block:: bash

   uv run isaaclab train --rl_library rsl_rl --task Isaac-Cartpole-MDP2 physics=newton_mjwarp
   uv run isaaclab play --rl_library rsl_rl --task Isaac-Cartpole-MDP2 physics=newton_mjwarp \
       --checkpoint latest --viz newton

The :ref:`environment browser <environment-browser>` lists every MDP2 task. The tasks run on ``physics=newton_mjwarp``.

``--checkpoint pretrained`` plays the checkpoint published for the task an MDP2 task migrates, such as
``Isaac-Cartpole`` for ``Isaac-Cartpole-MDP2``. The Franka and Kuka Allegro Lift tasks and the Franka and UR10 Reach
tasks have none yet: their observations or robot settings differ from the tasks they migrate. Tasks that migrate no
task, such as the SO-101 tasks, have none either.


Terms and uses
--------------

A term is a calculation with an implementation per backend: a batched Torch function, and a ``wp.func`` for one
world that MDP2 calls from the kernels it generates. A use binds a term to the data it reads and to its role in the
task. Inputs are named explicitly; nothing is gathered behind the term's back.

.. code-block:: python

   import warp as wp
   from isaaclab_experimental import mdp2


   @wp.func
   def _joint_vel_l1(world: int, joint_vel: wp.array2d(dtype=float), joint_ids: wp.array(dtype=wp.int32)) -> float:
       total = float(0.0)
       for k in range(joint_ids.shape[0]):
           total += wp.abs(joint_vel[world, joint_ids[k]])
       return total


   joint_vel_l1 = mdp2.Term(torch=lambda joint_vel, joint_ids: joint_vel[:, joint_ids].abs().sum(-1), warp=_joint_vel_l1)

   robot = mdp2.Entity("robot")
   cart_vel = mdp2.Reward(
       joint_vel_l1,
       inputs={"joint_vel": robot.joint_vel, "joint_ids": robot.joints("slider_to_cart")},
       weight=-0.01,
   )

The built-in terms are in :mod:`isaaclab_experimental.mdp2.mdp` and keep the names of their counterparts in
:mod:`isaaclab.envs.mdp`, except :data:`~isaaclab_experimental.mdp2.mdp.reset_joints`, which joins
``reset_joints_by_offset`` and ``reset_joints_by_scale``. A :class:`~isaaclab_experimental.mdp2.TaskCfg` groups the
uses by role, and :class:`~isaaclab_experimental.envs.MDP2RLEnvCfg` holds the task with its scene and simulation. See
``isaaclab_tasks_experimental/mdp2/cartpole`` for a complete task.

- **State.** A term can keep :class:`~isaaclab_experimental.mdp2.State` across steps, reset with its world's
  episode unless it is persistent. Other terms read it with :func:`~isaaclab_experimental.mdp2.term_state`.
- **Quantities.** A :class:`~isaaclab_experimental.mdp2.Quantity` computes a value per world once per step, which
  rewards, terminations, and events read as ``mdp2.quantities.<name>``.
- **Events** write scene fields in place. After the startup events, after the interval events in the worlds where
  they ran, and after all reset events, the scene makes the simulation see the written fields: joint and root state,
  fixed-base root poses, and gravity. It also does before a reset event that reads a field derived from written
  ones, such as body poses after joint writes, or that takes an entity whose fields were written; ``commit=True``
  forces it and ``commit=False`` skips it. Each commit takes the fields written since the last, so the commit after
  the reset events takes only those written after the last inferred one: a commit can reload what a later event
  changed, as selecting a rigid object's ``mesh_variant_ids`` reloads the masses that an event then randomizes.
  Where a field is the solver's own state, as Newton's joint positions and
  root state usually are, the commit only tells the solver which worlds changed; otherwise it passes them through the
  asset's ``write_*_to_sim_mask`` methods, which also update what the asset derives from them, such as the previous
  joint velocities of joint accelerations. Fields that the simulation computes, such as body
  poses, contact forces, and joint accelerations, are read-only, and the builder rejects uses that write them.
- **Randomness** comes from per-world streams that each use owns (``Term(random=True)`` passes ``rng``), so the Torch
  and Warp backends draw the same numbers. A stream starts from the seed, the use's name, and the world index, and
  advances every step, so an episode's values depend on the world that runs it and on the lengths of that world's
  earlier episodes. With ``MDP2EnvCfg.episode_streams`` (``finalize(episode_streams=True)``), episodes are numbered
  in the order they start, and a reset restarts a world's streams from the number of the episode it starts instead:
  episode ``k`` draws the same values in whichever world runs it, at any number of worlds, and
  ``reset(options={"episode_number": k})`` reruns it. Episode records then join on ``episode_number``. With episode
  streams enabled, terms can read the current number with ``inputs={"number": mdp2.episode_number}``, an ``int32``
  array of shape ``(num_worlds,)``. Reset events see the new numbers in reset worlds and the existing numbers in
  the others. Before a world's first reset its number is -1. Startup events still draw per world.


Declaring a task with config classes
------------------------------------

For a task with several variants, give each group of terms a
:func:`~isaaclab.utils.configclass` and use it as a field on a
:class:`~isaaclab_experimental.mdp2.TaskCfg` subclass. For example, this locomotion
component adds a policy, a critic with privileged velocity information, and a penalty
to a robot task that supplies the actions and resets.

.. code-block:: python

    from isaaclab_experimental import mdp2
    from isaaclab_experimental.mdp2 import mdp
    from isaaclab.utils import configclass

    robot = mdp2.Entity("robot")


    @configclass
    class PolicyCfg(mdp2.ObservationGroup):
        joint_pos = mdp.joint_pos_rel(robot)
        joint_vel: mdp2.Observation | None = mdp.joint_vel_rel(robot)


    @configclass
    class CriticCfg(PolicyCfg):
        base_velocity = mdp2.Observation(
            mdp.base_lin_vel,
            inputs={"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w},
        )


    @configclass
    class ObservationsCfg:
        policy: PolicyCfg = PolicyCfg()
        critic: CriticCfg = CriticCfg()


    @configclass
    class RewardsCfg:
        speed_cost = mdp.joint_vel_l1(robot.joints(".*"), weight=-0.01)


    @configclass
    class LocomotionCfg(mdp2.TaskCfg):
        observations: ObservationsCfg = ObservationsCfg()
        rewards: RewardsCfg = RewardsCfg()


    task = LocomotionCfg()
    task.rewards.speed_cost.weight = -0.02
    task.observations.policy.joint_vel.history_length = 3
    task.observations.critic.joint_vel = None

Assign the instance to ``env_cfg.task`` or pass it to ``mdp2.compose(robot_task, task)``.
The builder and composition collect fields in declaration order, including inherited
fields. Override a field in place or disable it with ``None``. A plain observation
config concatenates its terms. Inherit from ``ObservationGroup`` to also set
``concatenate``, ``shape``, ``history_by_step``, or ``history_newest_first``.

Each role can still be a dictionary, and ``subtasks`` stays one. A term defined with
:func:`~isaaclab_experimental.mdp2.typed_term`, such as ``mdp.joint_pos_rel``, is also the typed
constructor of its uses: ``mdp.joint_pos_rel(robot)`` binds the robot's fields by the names of the
term's inputs, and ``mdp2.Observation(mdp.joint_pos_rel, inputs=...)`` still binds them explicitly,
as a term that reads several entities needs.
Both give ordinary term uses, so tunables, noise and custom terms work in either style. For example, set ``env_cfg.task.events.reset_cart_position.params["offset"]`` on
Cartpole to change the pair of position and velocity ranges. ``compose`` and the builder work
on the dictionary form, which ``task.to_task_cfg()`` returns: code that reads a task's roles
should call it. It shares the term objects with the authoring config. Make edits before
building the MDP. No config lookup runs on a simulation step.

The registered environments use these groups under ``env_cfg.task``. For example, edit
``env_cfg.task.rewards.energy.weight`` on Ant or Humanoid. For the Go2 walk and stand split,
edit ``env_cfg.task.subtasks["stand"].rewards.flat_orientation_l2.weight`` to change only
the standing task. For a robot variant, see how ``velocity/config/anymal_d/trail_env_cfg.py``
extends the flat policy with a height scan and disables one inherited reward.


Building and inspecting
-----------------------

:class:`~isaaclab_experimental.mdp2.MDPBuilder` turns a task into an immutable
:class:`~isaaclab_experimental.mdp2.MDP`. Between adding the task and finalizing, the schedule can be inspected and
reordered within a phase. ``finalize`` reports every error at once, such as an input or param that no hook of the
term takes, with the names it does take, and ``mdp.describe()`` prints each op's layout and each runtime function's
steps.

.. code-block:: python

   builder = mdp2.MDPBuilder(scene_data.schema)
   builder.add_task(task)
   mdp = builder.finalize(device="cuda:0", backend="warp")
   print(mdp.describe())

:class:`~isaaclab_experimental.mdp2.MDPBuilder.replicate` runs different task configs, with their own rewards and
weights, in different worlds of one scene; :func:`~isaaclab_experimental.mdp2.split` does it from a task config.


Subtasks and progress
---------------------

A task may say when it is ``done``, and hold named subtasks, which are tasks too. Four functions combine tasks into
one:

.. list-table::
   :header-rows: 1

   * - Function
     - Subtasks run
     - The task is done
   * - :func:`~isaaclab_experimental.mdp2.compose`
     - in the same worlds, at the same steps
     - once ``require`` of them are (all by default)
   * - :func:`~isaaclab_experimental.mdp2.sequence`
     - in the same worlds, one after another
     - once the last one is
   * - :func:`~isaaclab_experimental.mdp2.split`
     - each in its own worlds
     - once the one of the world is
   * - :func:`~isaaclab_experimental.mdp2.choice`
     - one per episode and world, drawn at the reset
     - once the drawn one is

.. code-block:: python

   q = mdp2.quantities
   TASK = mdp2.compose(
       BASE,  # Uses of every step: observations, the action rate, the time limit
       mdp2.sequence(
           reach=mdp2.TaskCfg(rewards={"reach": ...}, done=q.near_object),
           grasp=mdp2.TaskCfg(rewards={"grasp": ...}, done=q.grasped, hold=3),
           lift=mdp2.Milestone(q.lifted),
       ),
   )
   terminations = {"success": mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done})}

- **Completion.** ``done`` is a field of one value per world, true where positive, that must hold for ``hold`` steps
  in a row, counted from the step after the task starts. A :class:`~isaaclab_experimental.mdp2.Milestone` is a task
  with only a completion. ``final=True`` (or ``False``) makes the parent done only while the subtask's completion
  still holds (or does not), and ``score`` weighs the subtask in the parent's score.
- **Stages.** A subtask of a sequence starts at the step after the previous one is done, and the last one keeps
  running. Its uses run only while it does: its rewards, terminations, commands, and events follow the subtask that
  ran when the step started, and its observations the one that runs after it. Starting restarts their state, timers,
  commands, and observation histories. Quantities are measurements: they run in every step, and only restart. Reset
  and startup events set up whole episodes, so they run at every reset; ``EventMode.START`` events run when their
  task starts, at the reset or during the episode, and at every reset for a task that always runs. Uses that the tasks define alike, but for their names, run as one
  while any of these tasks runs, so their state and histories carry on; a use of all of them is one of the sequence.
- **Repeats.** ``repeat=True`` counts a task's completions as ``mdp2.progress.<task>.count``, such as the drops of an
  object: once done, it restarts, with its subtasks and uses, when its completion no longer holds.
- **Tracked tasks.** ``tracked=True`` keeps a subtask out of its parent's completion and score, for an event to watch
  rather than a goal. It keeps its own progress, which the environment logs and records like any other, and only a
  subtask that runs together with others can be tracked, so the task it watches becomes a named subtask too:

  .. code-block:: python

     TASK = mdp2.compose(
         BASE,
         place=mdp2.sequence(...),  # Done and scored as the task
         drops=mdp2.sequence(  # Counted as progress.drops.count; each drop is a row of env.episode_events()["drops"]
             lifted=mdp2.Milestone(q.lifted, hold=10),
             dropped=mdp2.Milestone(q.dropped, hold=10),
             repeat=True,
             tracked=True,
         ),
         slips=mdp2.Milestone(q.slipped, repeat=True, tracked=True),  # An event of one condition
     )
- **Names.** The uses of a subtask get its name as a prefix, as in ``rewards.grasp.grasp``, except in a split, whose
  subtasks run apart. A subtask reads its own fields by their names, as a task alone does, so each stage of a
  sequence can have its own ``reached``: its commands and quantities, the ``term_state`` and ``tunable`` values of its
  uses, and its ``mdp2.progress``; inner names win. Observations and actions of subtasks that take turns (a sequence,
  a choice, or a split) share the columns of their name, as wide as the widest, so a ``goal`` of each stage, or the
  ``joint_pos`` of two robots in two world configs, is one input of the policy. Those of subtasks that run together
  get columns of their own, named with the subtask's name, as in ``left.joint_pos``;
  :func:`~isaaclab_experimental.mdp2.rename` binds a part to other entities, so that it can run twice.
  :meth:`~isaaclab_experimental.mdp2.MDP.spec` names the columns, with joint and body names, and
  :meth:`~isaaclab_experimental.mdp2.MDP.action_mask` and :meth:`~isaaclab_experimental.mdp2.MDP.observation_mask`
  give those each world takes and writes.
- **Progress.** Every task's progress is a set of fields that terms read: ``mdp2.progress.done``,
  ``mdp2.progress.grasp.done``, and also ``holding``, ``active``, ``score``, ``done_at``, ``started_at``, and a
  sequence's ``stage`` (observed with :data:`~isaaclab_experimental.mdp2.mdp.one_hot`). ``MDP2RLEnv`` logs whether each
  task was done as ``Progress/<task>``.


Backends and capture
--------------------

- **Warp** fuses the terms' ``wp.func`` s into a few generated kernels per runtime function. It is the fast path.
- **Torch** runs each term as a batched Torch function. It is the reference, and convenient for prototyping.

A Warp MDP runs the Torch hooks of a term that has no Warp ones between its kernels, so a task can start in Torch and
move its expensive terms to Warp. Both backends, and such mixed MDPs, are captured: ``MDP2Env`` replays each step
after the first as CUDA graphs. Torch work in a graph runs on Warp's stream and allocates from a private memory pool,
so it must not copy data from the host or draw from Torch's random generators; use the term's ``rng`` instead.

**Python hooks** can do anything Python can. A hook can take scene entities bound as inputs, such as
``inputs={"robot": robot}``, and call any of their methods (writers, setters) or launch its own kernels, and it can
keep host objects in ``cache``. It runs inside the graphs unless the term is ``capturable=False``, for code that reads
values on the host, or the hook takes entities of a scene whose commit cannot be captured, such as OvPhysX's: the
environment then captures the work before and after it, physics included, and runs it between the graphs. The
physical property events write through the assets' masked setters, so on Newton they run inside the graphs, also on
reset. An event that writes through an entity's methods declares it as an output,
``outputs={"robot": robot}``, so that the builder orders and commits around it. ``Term(init=fn)`` fills a term's
state once at startup, on the host, with ``fn(ctx, **params)``.

**The step is a list.** ``MDP2EnvCfg.step`` holds the built-in work of a control step, and ``reset_step`` that of a
reset, which a step's ``Step.RESET`` and ``reset()`` run; ``reset()`` then renders and observes. Insert a :class:`~isaaclab_experimental.envs.Stage` anywhere
in them; it calls ``fn(env)`` with full access to the environment, inside the step's graph unless
``capturable=False``:

.. code-block:: python

   cfg.step                # [Step.PHYSICS, Step.EVALUATE, Step.RESET, Step.RENDER, Step.OBSERVE]
   cfg.reset_step          # [ResetStep.EVENTS, ResetStep.COMMIT]

   cfg.step.insert(cfg.step.index(Step.PHYSICS) + 1, Stage(update_height_map))  # after the physics
   cfg.reset_step.append(Stage(move_objects))                                    # after the commit
   cfg.step.append(Stage(log_episode_length, capturable=False))                  # at the end, on the host

The built-in steps must each appear once, in this order, except the optional ``Step.RENDER``; the environment raises
otherwise.

The fused ``wp.func`` path is what makes MDP2 fast: one kernel per statement instead of fused kernels costs Go2
78 → 121 µs and Lift 234 → 293 µs per step at 4096 worlds, also inside a graph. Library terms use it; Python hooks and
stages are for what does not fit it.

A captured step replays what was recorded, so three things are fixed after the first steps, without an error if
they change:

- **Python in capturable hooks** runs once, during the capture: a branch on a host value takes the same path on every
  replay.
- **Params** are constants of the kernels and hooks: changing ``params`` has no effect.
- **Buffers** are bound by address: write the MDP's arrays in place, such as ``state.reward_weights.torch[:] = ...``,
  rather than assigning new ones.

Values that change while training, such as a curriculum's difficulty, belong in term state or quantities, which
terms read on the device: the Lift task's curriculum keeps its progress as the state of its ``adr`` event, and the
Reach tasks' :data:`~isaaclab_experimental.mdp2.mdp.step_threshold` switches at the first reset after a number of
``mdp2.steps``. Terms follow it by reading it: observation noise and a reward take a ``scale`` field, such as a
quantity that :data:`~isaaclab_experimental.mdp2.mdp.interpolate` ramps with the curriculum, while ``weight`` stays the
value that ``tune`` changes. A resumed run continues the curricula: ``MDP2Env.checkpoint`` returns ``mdp2.steps`` and
the term state declared ``State(checkpoint=True)``, and ``MDP2Env.restore`` copies it back in place. RSL-RL training
keeps it in its checkpoints and restores it on ``--resume``.

``MDP2EnvCfg.verify_capture = 20`` checks a task for such mistakes: before building, it steps the task uncaptured and
captured from the same seed and actions, on reproducible physics where the backend offers it, and raises at the first
value that differs, naming it and the Python code that runs inside the graphs.

Changing the physics model inside a graph, such as armatures in a reset event, makes every replayed step refresh the
solver's model: about 250 µs per step for 4096 Cartpole worlds on MJWarp. Randomize the model at startup where you
can.


Cameras, composition, and evaluation
------------------------------------

These features let an evaluation framework, such as Isaac Lab Arena, build its environments on MDP2: a policy such as
a vision-language-action model reads camera images and named observation terms, and the environment reports how each
episode ended.

- **Cameras** are scene entities whose data types are fields, such as ``external_camera.rgb``. ``MDP2Env`` renders
  the cameras that observations read once per control step at ``Step.RENDER``, after the resets, inside the step's
  CUDA graph, so that new episodes start with their own images; a step without ``Step.RENDER`` is an error when
  observations read cameras. Only observations may read cameras. With ``compute_final_obs``, the cameras also render
  before the evaluation, for the final observations.
- **Observation groups.** A group in :attr:`~isaaclab_experimental.mdp2.TaskCfg.observations` is a dict or a config
  class of uses, concatenated into one ``float32`` tensor, or an :class:`~isaaclab_experimental.mdp2.ObservationGroup`
  (see `Declaring a task with config classes`_). With
  ``concatenate=False``, the group is observed as a dict of tensors with each term's own shape and type, such as
  ``uint8`` images. Histories are oldest first, or newest first with ``history_newest_first=True``, as some
  deployment runtimes expect, and each term holds its whole history in turn. With ``history_by_step=True``, each step
  of the history holds every term instead, as MDP1's ``history_order="time"`` does, so that
  ``ObservationGroup(terms, shape=(history_length, columns), history_by_step=True)`` gives a sequence policy one row of
  all terms per step. A concatenated group with a ``shape`` is observed in that shape: its terms stack along the first
  dimension, or along the second by step. A convolutional policy takes the last two frames of
  :data:`~isaaclab_experimental.mdp2.mdp.image_rgb`, channel first and normalized by a ``mean`` and ``std`` per
  channel, from ``ObservationGroup({"image": image}, shape=(6, height, width))`` with ``history_length=2``.
  :meth:`~isaaclab_experimental.mdp2.MDP.spec` gives the columns of each term's first step in the buffer and the
  stride to its next step.
- **Action terms.** A :class:`~isaaclab_experimental.mdp2.DirectAction` scales its columns of the action into a
  field. An :class:`~isaaclab_experimental.mdp2.Action` runs a term's hook on its columns instead, such as
  :data:`~isaaclab_experimental.mdp2.mdp.binary_joint_position` for a gripper, which closes on either side of a
  threshold, as MDP1's binary joint actions do. A Python hook takes ``mask``, the worlds where the action applies,
  such as those that drew its task of a choice, and writes only there.
- **Composition.** :func:`~isaaclab_experimental.mdp2.compose` merges partial task configs term by term, such as
  those of a scene, an embodiment, and a task, and reports uses that two of them define; a later part removes a use
  by setting it to ``None``. Uses keep the order of the parts. A base task leaves the uses that each task built on it
  must set ``mdp2.MISSING``, as the Reach and Lift tasks do for each robot, and the builder reports those left unset.
- **Success** is the completion of the task, built from milestones and subtasks (see `Subtasks and progress`_),
  which a :class:`~isaaclab_experimental.mdp2.Termination` ends the episode on.
- **Episode budget.** With ``episode_budget``, ``MDP2RLEnv`` runs that many episodes over its worlds, then stops them,
  and records each episode on the device: its world, length, how it ended, its ``Quantity(record=True)`` values, and
  the step at which each task was done. :meth:`~isaaclab_experimental.envs.MDP2RLEnv.episode_records` returns them.
  With ``record_episode_events``, :meth:`~isaaclab_experimental.envs.MDP2RLEnv.episode_events` returns, for each task
  that repeats, a row per time it was done: its world, episode, and step, which join the episode's record. Its rows
  fit any run, as a task repeats at most once per step, so they need a time limit and take budget × time-limit steps ×
  12 bytes per repeating task.

.. code-block:: python

   cfg.episode_budget = 50
   env = MDP2RLEnv(cfg)
   obs, _ = env.reset()
   while env.episodes_completed < cfg.episode_budget:
       obs, *_ = env.step(policy(obs["policy"], obs["camera_obs"]))
   success_rate = env.episode_records()["termination/success"].mean()

To evaluate for a number of steps instead, set ``record_step_results`` and read the episodes that ended after each
step, before the next step replaces them. The records then also hold each subtask's score, whether it was active, and
its hold streak. :meth:`~isaaclab_experimental.envs.MDP2RLEnv.step_events` returns the repeating tasks done in the step.

.. code-block:: python

   cfg.record_step_results = True
   env = MDP2RLEnv(cfg)
   obs, _ = env.reset()
   for _ in range(num_steps):
       obs, *_ = env.step(policy(obs["policy"]))
       ended = env.completed_episode_records()

To keep a reset sample with the episode that used it, map the event's state name to an episode record
name. For example, if a reset term stores the mass it drew in ``value``, set
``record_state={"value": "gear.mass"}`` on its :class:`~isaaclab_experimental.mdp2.Event`. Read the samples
from ``env.episode_records()["gear.mass"]``. Each row holds the state at episode end, before that world
resets again. The setting adds no quantity or training metric.

Declare the sample as ``mdp2.State(persistent=True)`` so it survives the state reset that follows the
event. A scalar per world gives a tensor of shape ``(episodes,)``. A vector such as
``mdp2.State(("worlds", 3), persistent=True)`` gives ``(episodes, 3)``. All world configs must record the
same fields under the same names, distinct from other episode record columns.


External terms
--------------

An :class:`~isaaclab_experimental.mdp2.ExternalTerm` is a term whose calculation runs off the step: a world model, a
teleoperation device, a language model, a policy server. It is used like any other term, as an observation, a
quantity, or an action, so it composes with ``when``, subtasks, and ``update_task``. Its ``compute`` gets copies of the
inputs it names and returns the output of every world, or None when it has none yet. The environment runs it in a
worker and stops the worker when it closes.

.. code-block:: python

   # A world model renders the observation of each step, from the action and the state that the step reached.
   frames = mdp2.ExternalTerm(compute=world_model.generate, shape=("worlds", 3, 224, 224), start=world_model.load)
   observations = {
       "policy": {"frames": mdp2.Observation(frames, inputs={"action": mdp2.last_action, "joint_pos": robot.joint_pos})}
   }

   # A device stands in for the policy of the arm; the step waits, without stepping the physics, until it has a
   # valid frame. The task's arm action scales and writes what the device gives, as it does a policy's.
   def teleop_action(joint_pos, episode_length):
       if (episode_length == 0).any():  # A world started an episode
           device.notify_reset()
       frame = device.advance()  # None until the device tracks
       return None if frame is None else retarget(frame, joint_pos)  # A row of the arm's action per world

   teleop = mdp2.ExternalTerm(compute=teleop_action, shape=("worlds", 0), executor=mdp2.Executor.INLINE)
   actions = {
       "arm": mdp2.DirectAction(
           robot.joint_pos_target, subset=robot.joints("panda_joint.*"), offset=robot.default_joint_pos, scale=0.5
       ),
       "teleop": mdp2.Action(
           teleop,
           inputs={"joint_pos": robot.joint_pos, "episode_length": mdp2.episode_length},
           outputs={"arm": mdp2.actions.arm},
       ),
   }

- **Waiting or holding.** With ``on_missing=OnMissing.WAIT``, the default, the step blocks until the result of its own
  request arrives: the physics does not advance and the viewer keeps rendering. ``timeout`` bounds the wait. With
  ``OnMissing.HOLD``, the step goes on with the last result and takes a new one at the step after it arrives, so input
  may come at any time.
- **Where it waits.** An action waits where the step starts, before the physics. An observation or a quantity waits
  where it is computed, such as after the cameras rendered, which splits the step's CUDA graph in two there. A holding
  term only reads its buffer, inside the graph, so it adds no graph; where the step starts, the environment takes a
  result that arrived and copies the inputs of the next request.
- **Actions.** An external action stands in for the policy: its outputs name actions of the task, as in
  ``mdp2.actions.arm``, and its result replaces their columns of the action before the step takes it. The task stays
  as it trains: its actions scale, clip and write what the device gives, ``mdp2.last_action`` and a recorded action
  hold it, and the policy keeps the columns of the other actions, such as the legs of the same robot. The term takes
  no columns of its own, ``shape=("worlds", 0)``. A world without a result of its episode keeps the columns that the
  caller gave, before a holding device's first result and after a reset: with zeros from the caller and the default
  joint positions as the action's offset, as above, the arm holds its default pose until the device has a result.
- **Inputs.** A request copies its inputs, so ``compute`` may keep and change them, and they are as old as the
  request: a holding ``compute`` that blocks on a peer returns a result of the state it was asked with. An external
  action may read cameras, such as an agent that acts on images, and sees the frames that the last step rendered.
- **Resets.** A reset clears the output of a holding term in its worlds, and these worlds drop the result of a request
  from their last episode. For a device to end an episode, let ``compute`` write a flag that a termination of the
  task reads, which ends the episode of a world in the same step; ``post(lambda env: env.reset())`` resets every
  world where the next step starts.
- **Where it runs.** A term waits only in steps where it runs in some world: a device of a later task of a sequence
  does not hold up the tasks before it. ``start``, ``compute`` and ``close`` run in the term's worker, so ``close``
  runs after the last ``compute`` returned.
- **Executors.** ``Executor.THREAD`` runs ``compute`` in a thread of its own, for calls that wait on a device or a
  network. ``Executor.INLINE`` runs it in the thread that steps, for devices that must be polled from it.
- **Acting on the task.** A ``compute`` that names ``post`` gets a function that takes ``fn(env)`` to run where the next
  step starts, such as ``post(lambda env: env.tune("rewards.track.weight", 3.0))``.
  :meth:`~isaaclab_experimental.envs.MDP2Env.post` does the same from any thread.

Measured on Cartpole at 4096 worlds: 364 µs per step without external terms, 372 µs with a holding observation, and
385 µs with a waiting one whose ``compute`` doubles the joint positions.

A world model that also stands in for the physics is an observation that takes ``mdp2.last_action``: it generates
each step's frames from the action, and a second external term as a quantity gives the rewards and terminations its
state. The simulation still steps, as ``Step.PHYSICS`` is not optional, and an external term cannot write the scene's
state.

A waiting quantity that observations read is computed again after resets, so it waits twice per step, as does a waiting
observation with ``compute_final_obs``: wait in an observation, without final observations. ``verify_capture`` starts
the workers in its two runs, and compares equal only if ``compute`` gives the same results in both. ``compute`` runs in
the environment's process: one that runs much Python between its calls delays the steps of a thread executor.


Stepping some of the worlds
---------------------------

A controller that decides per group of worlds, such as a language model per robot, has an action ready for some
groups and not for others, and the groups differ from one decision to the next. An
:class:`~isaaclab_experimental.envs.MDP2SplitEnv` gives each subtask of a :func:`~isaaclab_experimental.mdp2.split` a
simulation of its own, and steps the groups it is asked to:

.. code-block:: python

   cfg.scene.num_envs = 96
   cfg.task = mdp2.split(worlds={"arm_a": 64, "arm_b": 32}, arm_a=task, arm_b=task)
   env = MDP2SplitEnv(cfg)

   obs, _ = env.reset()
   obs, rewards, terminated, truncated, extras = env.step(actions, groups=["arm_a"])
   extras["stepped"]            # The worlds that stepped: the first 64
   env.groups["arm_b"].tune("rewards.track.weight", 2.0)

The worlds of the groups that do not step stay exactly as they are: their physics, episode lengths, timers, and random
streams do not advance, and their rows of the observations, rewards, and flags keep what their last step returned. A
group that steps takes the same step as an environment of its task alone. A group that steps in more calls than
another runs at a higher rate; ``groups`` defaults to all of them.

A group steps as a whole: worlds that must step on their own each need a group. Each group is an
:class:`~isaaclab_experimental.envs.MDP2RLEnv` with its own simulation, scene, Newton model, and CUDA graph, in
``env.groups``, built from the config with its share of the worlds, so the groups cannot interact. The groups share the
rows of the same tensors, so their actions and observations must have the same shapes. The graphs of a group write its
rows of the results, so a step copies none of them: it returns views that the next step overwrites. A group's logs
are read with ``env.groups[name].read_logs()``. Only Newton physics runs several simulations in
one process, and the viewer and the RL library wrappers are not supported yet.

The graphs of the groups replay side by side on up to 8 CUDA streams, since a graph costs about the same for 64 worlds
as for 4096: its kernels are small and run one after another. On the Ant task with 4096 worlds in all, on an RTX PRO
6000, a call that steps all, a quarter, or one of the groups takes:

.. list-table::
   :header-rows: 1

   * - Groups × worlds
     - All groups
     - All, one stream
     - A quarter
     - One group
     - Build
   * - 1 × 4096 (``MDP2RLEnv``)
     - 0.9 ms
     -
     -
     -
     - 4 s
   * - 1 × 4096
     - 0.9 ms
     -
     -
     -
     - 3 s
   * - 4 × 1024
     - 1.0 ms
     - 2.8 ms
     - 0.68 ms
     - 0.75 ms
     - 4 s
   * - 16 × 256
     - 2.2 ms
     - 11 ms
     - 0.79 ms
     - 0.66 ms
     - 5 s
   * - 64 × 64
     - 8.2 ms
     - 43 ms
     - 2.0 ms
     - 0.63 ms
     - 11 s
   * - 256 × 16
     - 38 ms
     - 169 ms
     - 6.9 ms
     - 0.61 ms
     - 41 s
   * - 1024 × 4
     - 180 ms
     - 672 ms
     - 33 ms
     - 0.61 ms
     - 141 s
   * - 2048 × 2
     - 358 ms
     - 1295 ms
     - 82 ms
     - 0.58 ms
     - 293 s
   * - 4096 × 1
     - 705 ms
     - 2482 ms
     - 169 ms
     - 0.55 ms
     - 560 s

One group in an ``MDP2SplitEnv`` costs what the plain environment does, within the noise of the measurement. Many
small groups suit controllers that are slower than the simulation, not training: stepping every one of 64 groups takes 9
times as long as one simulation of the same worlds. A group takes about 0.14 s to build, so 4096 groups of one world
take 9 minutes.

An :class:`~isaaclab_experimental.mdp2.ExternalTerm` works in a group as in any environment: a group that waits for one
runs between its graphs while the others replay theirs. ``verify_capture`` is not supported in an ``MDP2SplitEnv`` yet.


Logging
-------

``MDP2RLEnv`` logs under MDP1's tags, so the curves of a task compare across the two:
``Episode_Reward/<term>`` and ``Episode_Termination/<term>`` over the episodes that ended, and recorded quantities.
A ``Quantity(record=True)`` logs under ``Metrics/<name>``, and ``record="<tag>"`` under that tag, such as
``Metrics/base_velocity/error_vel_xy`` or ``Curriculum/adr``; two quantities may not log under one tag. Each task's
``Metrics/success_rate`` is a recorded quantity. :mod:`~isaaclab_experimental.mdp2.mdp.metrics` holds MDP1's metrics as
terms: :data:`~isaaclab_experimental.mdp2.mdp.episode_mean` averages a quantity over the episode, and
:data:`~isaaclab_experimental.mdp2.mdp.reached` holds whether it was ever reached.

The environment reduces its logs inside the step's CUDA graph, and adds them up over the steps, so that logging
neither syncs the host nor copies per step:

- ``extras["log"]`` holds views of the last step's values, as MDP1 logs them.
- :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_logs` returns their mean over the steps since the last read. The
  RSL-RL runner reads them once per iteration, in place of the logs of each step.
- :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_images` renders the camera images of
  :attr:`~isaaclab_experimental.envs.MDP2RLEnvCfg.images`, tiled by an :class:`~isaaclab.visualizers.ImageViewCfg`,
  at most once per ``image_interval`` steps; the RSL-RL runner logs them as ``images``. A camera renders for them only
  when they are read.
- ``video_recorders`` record videos as MDP1's do. A camera they record renders every step, so the step needs
  ``Step.RENDER``.


Changing a task while it trains
-------------------------------

The values and structure of a task can change while it runs, at the cost of what they invalidate.

.. code-block:: python

   track = mdp2.Reward(mdp.track_lin_vel_xy_exp, ..., params={"std": mdp2.Tunable(0.5)}, weight=mdp2.Tunable(1.5))
   rewards = {"track": track}
   env.tune("rewards.track.weight", 3.0)                              # In each world at its next reset
   env.tune("rewards.track.std", 0.25, worlds=slice(0, 2048), at="step")  # From the next step

   rewards = {"stand_still": mdp2.Reward(..., when=mdp2.commands.standing)}  # Only where the mode command says so
   env.update_task(new_task)                                           # Recompile on the same scene, keep the state

- **Runtime values.** A param declared :class:`~isaaclab_experimental.mdp2.Tunable` is a field of one value per
  world, ``mdp2.tunable(use, name)``, which ``wp.func`` s take as their world's value and other terms and events may
  read and write, such as a curriculum; a tunable reward weight is the reward's column of ``state.reward_weights``.
  :meth:`~isaaclab_experimental.envs.MDP2Env.tune` changes either in place while graphs replay, at each world's next
  reset by default, so that no episode mixes two values, and leaves the other values alone; each world counts the
  tunings that took effect in ``state.revision``, which episode records hold. Tasks without tunable values compile
  to the same kernels.
- **Switches.** ``when`` on a reward, termination, observation, command, or interval event runs it where a field was
  positive at the start of the step, and restarts it where it turns on; ``when=mdp2.Tunable(True)`` is a switch per
  world that ``tune`` flips.
- **Multi-task learning.** :func:`~isaaclab_experimental.mdp2.choice` draws one subtask per episode and world, by
  weights; ``Progress/<task>`` logs each over the worlds that drew it.
- **Variations.** :func:`~isaaclab_experimental.mdp2.mdp.variation` draws a value per world at every reset, writes it
  to the scene, and records it per episode: :class:`~isaaclab_experimental.mdp2.mdp.Uniform` in a tunable range,
  :class:`~isaaclab_experimental.mdp2.mdp.Choice`, or :class:`~isaaclab_experimental.mdp2.mdp.Replay` of recorded
  values in the order of the resets, which does not depend on the number of worlds.
- **Actions at two rates.** ``rate=ActionRate.CONTROL`` applies an action once per control step, before the physics
  steps, such as an embedded whole-body controller that writes joint targets; the default applies it before every
  physics step. Tasks of a sequence may take actions of their own.
- **New structure.** :meth:`~isaaclab_experimental.envs.MDP2Env.update_task` builds another task on the same scene
  and carries over, with :func:`~isaaclab_experimental.mdp2.migrate`, the state, random streams, and tunable values
  of the uses that both have, while other weights and params are the new task's; it truncates the episodes by
  default, and the next step compiles and captures anew.

Measured on Go2 at 4096 worlds (MDP time per step, physics replaced by nothing): the plain task 64 µs, every reward
weight and tracking width tunable 64 µs, all rewards switched 72 µs, the rewards in two stages of a sequence 74 µs.

Editing a running scene
^^^^^^^^^^^^^^^^^^^^^^^

:meth:`~isaaclab_experimental.envs.MDP2Env.recompose` switches a running environment to another config, such as one
with an object and a reward that reads it. A worker thread builds the new environment while the current one steps.

.. code-block:: python

   import copy

   cfg = copy.copy(env.cfg)
   cfg.scene = copy.copy(cfg.scene)
   cfg.scene.target = target_cfg
   cfg.task = mdp2.compose(cfg.task, mdp2.TaskCfg(rewards={"inspect": inspect_reward}))
   env.recompose(cfg, at="step")

   while running:
       env.step(actions)  # The first step that finds the new environment built switches to it.

With ``at="step"``, episodes go on, with the root and joint states carried over by entity and joint name, so the actions
must keep their width and a generated terrain must stay the same. With ``at="reset"``, the default, the next
``env.reset()`` switches, and waits for the build if it is not done. The state of the MDP carries over in both cases, as
in ``update_task``, which is faster where only the task changes. Errors of the build raise from ``step`` or ``reset``,
and the environment keeps running as it was.

- An entity whose ``init_state`` changed starts from the new one, and a changed gravity applies. What terms with an
  ``init`` hook keep, such as default masses or the value that a ``Choice`` variation drew, starts over.
- ``env.cfg`` is the new config after the switch. Get spaces and views again then, and do not change the config before.
- Startup events run in the new scene. What events drew in the old model, such as randomized actuator gains, is lost: a
  step edit goes on with the values of the config and the startup events until each world's next reset.
- Sensor histories, solver caches, and the states and success statistics of
  :data:`~isaaclab_experimental.mdp2.mdp.reset_to_states`, which are built for a scene, start over, and the first steps
  compile and capture anew.
- The worker shares the CPU and GPU with the steps, which slows them, and needs memory for both scenes. Startup hooks run
  on it. As for any environment, a ``seed`` in the config reseeds the global random generators; None leaves them.
- Only ``step`` and ``reset`` may launch Warp work during the build.
- It needs Newton physics without a viewer or video recorders, and the same number of worlds. It does not apply to the
  groups of an :class:`~isaaclab_experimental.envs.MDP2SplitEnv`.


Porting from Arena
------------------

.. list-table::
   :header-rows: 1

   * - Arena
     - MDP2
   * - ``CompletionCriteria`` with subtasks
     - a task with ``done`` or milestones, combined with ``compose`` or ``sequence``
   * - ``subtasks_are_sequential``
     - :func:`~isaaclab_experimental.mdp2.sequence` rather than :func:`~isaaclab_experimental.mdp2.compose`
   * - ``K`` of the subtasks
     - ``compose(..., require=K)``
   * - ``desired_subtask_success_state``
     - ``final=True`` or ``False`` on the subtask
   * - ``TrueForConsecutiveSteps``
     - ``hold=n``
   * - ``object_on_destination``
     - :data:`~isaaclab_experimental.mdp2.mdp.resting_on`, held with ``hold``
   * - tracked events
     - a subtask with ``repeat=True, tracked=True``, counted as ``progress.<task>.count``, each time it was done in
       ``env.episode_events()[<task>]`` with ``record_episode_events``
   * - run-time variations and their JSONL records
     - :func:`~isaaclab_experimental.mdp2.mdp.variation`, with ``episode_budget`` records
   * - per-episode results
     - ``env.episode_records()``: ``progress/<task>`` (the step it was done), ``progress/score``, recorded quantities
   * - configclass merging of scene, embodiment, and task
     - :func:`~isaaclab_experimental.mdp2.compose`, and :func:`~isaaclab_experimental.mdp2.rename` for a part twice


Limitations
-----------

- OvPhysX reads and writes the scene with synchronizing calls, so its scene writes, the hooks that take scene
  entities, and the renders run between the graphs of a step. Its gravity is scene-wide: a commit of ``gravity_w``
  sets every world's to that of the first committed world.
- Different robots in different worlds are not supported, since Newton's articulation views need homogeneous worlds;
  different task configs on the same robot are.
- The environments support Isaac Lab actuators with :attr:`~isaaclab.actuators.ActuatorBase.capturable`, and
  Newton's own actuators, which run delayed, BAM, and network ones. Newton cannot capture networks loaded from
  TorchScript checkpoints, so with them the physics and the scene reset run between the graphs. Isaac Lab's own
  delayed actuators and actuator networks are not supported: Newton runs delayed PD actuators itself unless
  ``use_newton_actuators=False``, but not :class:`~isaaclab.actuators.DelayedImplicitActuator`, which Isaac Lab runs.
- Joint and body orderings (``ArticulationCfg.joint_ordering`` and ``body_ordering``) are not supported: terms read
  the asset's data in kernels, and orderings make the asset keep reordered copies that it refreshes outside the
  graphs.
- Rendering runs on the host after each control step, outside the CUDA graphs: at most once per control step, when
  one of its physics steps reaches ``sim.render_interval``, and after the step's resets (MDP1 renders inside the
  decimation loop, before resets). ``render_enabled`` and ``num_rerenders_on_reset`` are not supported.
- A step that replays as a CUDA graph does the host work of its physics steps once, after the replay
  (:meth:`~isaaclab.sim.SimulationContext.after_replay`): it counts them, advances the simulation time, and waits
  while a visualizer pauses training. The solver's post-step host checks do not run.
- Asset data that is derived on demand, such as ``root_lin_vel_b``, is not refreshed by a captured step. Terms read
  the fields of the scene data, which alias the solver state; code outside the MDP that reads asset data between
  steps should use those too, for example ``root_com_vel_w`` rotated by ``root_link_pose_w``.
