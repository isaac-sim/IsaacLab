:orphan:

.. Maintenance notes

   This tutorial is the source of truth for the ``isaaclab-randomizing-with-events`` agent skill
   (:isaaclab-source:`skills/user/domain-randomization-events/ <skills/user/domain-randomization-events/SKILL.md>`).
   When you change this page, update the skill so agent guidance stays in sync. See
   :doc:`/source/developer-tools/agent_skills`.

.. _tutorial-create-direct-rl-env:

Creating a Direct Workflow RL Environment
=========================================

.. currentmodule:: isaaclab

A direct environment defines actions, observations, rewards, and resets as methods
on :class:`envs.DirectRLEnv`. See :ref:`feature-workflows` for a comparison with
manager-based environments.

In this tutorial, we will configure the cartpole environment using the direct workflow implementation to create a task
for balancing the pole upright. We will declare its scene and implement actions, resets, rewards, and observations.


The Code
~~~~~~~~

For this tutorial, we use the cartpole environment defined in ``isaaclab_tasks.core.cartpole`` module.

.. dropdown:: Code for cartpole_direct_env.py
   :icon: code

   .. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
      :language: python
      :linenos:


The Code Explained
~~~~~~~~~~~~~~~~~~

Similar to the manager-based environments, a configuration class is defined for the task to hold settings
for the simulation parameters, the scene, the actors, and the task. With the direct workflow implementation,
the :class:`envs.DirectRLEnvCfg` class is used as the base class for configurations.
Since the direct workflow implementation does not use Action and Observation managers, the task
config should define the number of actions and observations for the environment.

.. code-block:: python

   @configclass
   class CartpoleEnvCfg(DirectRLEnvCfg):
      ...
      action_space = 1
      observation_space = 4
      state_space = 0

The config class can also be used to define task-specific attributes, such as scaling for reward terms
and thresholds for reset conditions.

.. code-block:: python

   @configclass
   class CartpoleEnvCfg(DirectRLEnvCfg):
      ...
      # reset
      max_cart_pos = 3.0
      initial_pole_angle_range = (-0.25 * math.pi, 0.25 * math.pi)  # [rad]

      # reward scales
      rew_scale_alive = 1.0
      rew_scale_terminated = -2.0
      rew_scale_pole_pos = -1.0
      rew_scale_cart_vel = -0.01
      rew_scale_pole_vel = -0.005

When creating a new environment, the code should define a new class that inherits from :class:`~isaaclab.envs.DirectRLEnv`.

.. code-block:: python

   class CartpoleEnv(DirectRLEnv):
      cfg: CartpoleEnvCfg

      def __init__(self, cfg: CartpoleEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

The class can also hold class variables that are accessible by all functions in the class,
including functions for applying actions, computing resets, rewards, and observations.

Scene Creation
--------------

Direct and manager-based environments use the same declarative scene lifecycle. Define the
assets and sensors on an :class:`~isaaclab.scene.InteractiveSceneCfg` subclass:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env_cfg.py
   :language: python
   :pyobject: CartpoleSceneCfg

Assign that configuration to the task's ``scene`` field. :class:`~isaaclab.envs.DirectRLEnv`
constructs the scene and completes its one clone lifecycle before the task constructor resumes.
Task code can then keep a convenient reference to a declared entity:

.. code-block:: python

   self.cartpole = self.scene["cartpole"]

Defining Rewards
----------------

Reward function should be defined in the ``_get_rewards(self)`` API, which returns the reward
buffer as a return value. Within this function, the task is free to implement the logic of
the reward function. In this example, we implement a Pytorch JIT function that computes
the various components of the reward function.

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
   :language: python
   :pyobject: CartpoleEnv._get_rewards

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
   :language: python
   :pyobject: compute_rewards


Defining Observations
---------------------

The observation buffer should be computed in the ``_get_observations(self)`` function,
which constructs the observation buffer for the environment. At the end of this API,
a dictionary should be returned that contains ``policy`` as the key, and the full
observation buffer as the value. For asymmetric policies, the dictionary should also
include the key ``critic`` and the states buffer as the value.

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
   :language: python
   :pyobject: CartpoleEnv._get_observations

Computing Dones and Performing Resets
-------------------------------------

Populating the ``dones`` buffer should be done in the ``_get_dones(self)`` method.
This method is free to implement logic that computes which environments would need to be reset
and which environments have reached the episode length limit. Both results should be
returned by the ``_get_dones(self)`` function, in the form of a tuple of boolean tensors.

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
   :language: python
   :pyobject: CartpoleEnv._get_dones

Once the indices for environments requiring reset have been computed, the ``_reset_idx(self, env_ids)``
function performs the reset operations on those environments. Within this function, new states
for the environments requiring reset should be set directly into simulation.

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
   :language: python
   :pyobject: CartpoleEnv._reset_idx

Applying Actions
----------------

There are two APIs that are designed for working with actions. The ``_pre_physics_step(self, actions)`` takes in actions
from the policy as an argument and is called once per RL step, prior to taking any physics steps. This function can
be used to process the actions buffer from the policy and cache the data in a class variable for the environment.

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
   :language: python
   :pyobject: CartpoleEnv._pre_physics_step

The ``_apply_action(self)`` API is called ``decimation`` number of times for each RL step, prior to taking
each physics step. This provides more flexibility for environments where actions should be applied
for each physics step.

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_env.py
   :language: python
   :pyobject: CartpoleEnv._apply_action


The Code Execution
~~~~~~~~~~~~~~~~~~

To run training for the direct workflow Cartpole environment, we can use the following command:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

         uv run --extra rl-games isaaclab train --rl_library rl_games --task=Isaac-Cartpole-Direct

.. figure:: ../_static/tutorials/tutorial_create_direct_workflow.jpg
    :align: center
    :figwidth: 100%
    :alt: result of train.py

All direct workflow tasks have the suffix ``-Direct`` added to the task name to differentiate the implementation style.


Domain Randomization
~~~~~~~~~~~~~~~~~~~~

In the direct workflow, domain randomization configuration uses the :class:`~isaaclab.utils.configclass` module
to specify a configuration class consisting of :class:`~managers.EventTermCfg` variables.

Below is an example of a configuration class for domain randomization:

.. code-block:: python

  @configclass
  class EventCfg:
    robot_physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.7, 1.3),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (1.0, 1.0),
            "num_buckets": 250,
        },
    )
    robot_joint_stiffness_and_damping = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.75, 1.5),
            "damping_distribution_params": (0.3, 3.0),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    reset_gravity = EventTerm(
        func=mdp.randomize_physics_scene_gravity,
        mode="interval",
        is_global_time=True,
        interval_range_s=(36.0, 36.0),  # time_s = num_steps * (decimation * dt)
        params={
            "gravity_distribution_params": ([0.0, 0.0, 0.0], [0.0, 0.0, 0.4]),
            "operation": "add",
            "distribution": "gaussian",
        },
    )

Each ``EventTerm`` object is of the :class:`~managers.EventTermCfg` class and takes in a ``func`` parameter
for specifying the function to call during randomization, a ``mode`` parameter, which can be ``startup``,
``reset`` or ``interval``. The ``params`` dictionary should provide the necessary arguments to the
function that is specified in the ``func`` parameter.
Functions specified as ``func`` for the ``EventTerm`` can be found in the :class:`~envs.mdp.events` module.

Note that as part of the ``"asset_cfg": SceneEntityCfg("robot", body_names=".*")`` parameter, the name of
the actor ``"robot"`` is provided, along with the body or joint names specified as a regex expression,
which will be the actors and bodies/joints that will have randomization applied.

Once the ``configclass`` for the randomization terms have been set up, the class must be added
to the base config class for the task and be assigned to the variable ``events``.

.. code-block:: python

  @configclass
  class MyTaskConfig:
    events: EventCfg = EventCfg()


Action and Observation Noise
----------------------------

Actions and observation noise can also be added using the :class:`~utils.configclass` module.
Action and observation noise configs must be added to the main task config using the
``action_noise_model`` and ``observation_noise_model`` variables:

.. code-block:: python

  @configclass
  class MyTaskConfig:

      # at every time-step add gaussian noise + bias. The bias is a gaussian sampled at reset
      action_noise_model: NoiseModelWithAdditiveBiasCfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.05, operation="add"),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.015, operation="abs"),
      )

      # at every time-step add gaussian noise + bias. The bias is a gaussian sampled at reset
      observation_noise_model: NoiseModelWithAdditiveBiasCfg = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.002, operation="add"),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=0.0001, operation="abs"),
      )


:class:`~.utils.noise.NoiseModelWithAdditiveBiasCfg` can be used to sample both uncorrelated noise
per step as well as correlated noise that is re-sampled at reset time.

The ``noise_cfg`` term specifies the Gaussian distribution that will be sampled at each
step for all environments. This noise will be added to the corresponding actions and
observations buffers at every step.

The ``bias_noise_cfg`` term specifies the Gaussian distribution for the correlated noise
that will be sampled at reset time for the environments being reset. The same noise
will be applied each step for the remaining of the episode for the environments and
resampled at the next reset.

If only per-step noise is desired, :class:`~utils.noise.GaussianNoiseCfg` can be used
to specify an additive Gaussian distribution that adds the sampled noise to the input buffer.

.. code-block:: python

  @configclass
  class MyTaskConfig:
    action_noise_model: GaussianNoiseCfg = GaussianNoiseCfg(mean=0.0, std=0.05, operation="add")


Evaluating a Policy with Observation Faults
-------------------------------------------

How much return does a cartpole policy lose if the pole angle reading freezes for half a second?
Run the same deterministic, feedforward ``policy`` with the same seed twice. The nominal run uses an
empty fault list. The second run holds the pole angle (column 1) at its step 60 reading for 30 policy
steps. Cartpole runs at 60 policy steps per second and the reset observation is step 0.

.. code-block:: python

   import gymnasium as gym
   import torch
   from isaaclab.app import launch_simulation
   from isaaclab.utils import clone
   from isaaclab.utils.faults import FaultModelCfg, FaultSpecCfg
   from isaaclab_tasks.utils import resolve_task_config

   task = "Isaac-Cartpole-Direct"
   cfg, _ = resolve_task_config(task, "", play_mode=True, overrides=[])
   cfg.seed = 42
   freeze = FaultSpecCfg(kind="freeze", index_range=(1, 2), onset=60, duration=30)
   first_returns = {}
   with launch_simulation(cfg):
       for name, faults in [("nominal", []), ("frozen", [freeze])]:
           run_cfg = clone(cfg)
           run_cfg.observation_fault_model = FaultModelCfg(faults=faults)
           run_cfg.log_dir = f"logs/{name}"
           with gym.make(task, cfg=run_cfg) as env, torch.inference_mode():
               obs, _ = env.reset(seed=cfg.seed)
               returns = torch.zeros(env.unwrapped.num_envs, device=env.unwrapped.device)
               alive = torch.ones_like(returns, dtype=torch.bool)
               exposure = torch.zeros_like(returns, dtype=torch.int32)
               for _ in range(env.unwrapped.max_episode_length):
                   if faults:
                       exposure += alive & env.unwrapped.observation_fault_model.active[:, 0]
                   obs, reward, terminated, truncated, _ = env.step(policy(obs["policy"]))
                   returns += reward * alive
                   alive &= ~(terminated | truncated)
               first_returns[name] = returns
               print(name, returns.mean().item())
               if faults:
                   none = (exposure == 0).sum().item()
                   full = (exposure == freeze.duration).sum().item()
                   print("No, partial, full exposure", none, exposure.numel() - none - full, full)
   print("Mean paired change", (first_returns["frozen"] - first_returns["nominal"]).mean().item())

The mask counts only the first episode in each environment, including its final reward.
Count exposure just before calling the policy. After a reset, ``active`` describes the next
episode. Report how many first episodes saw zero, 1–29 or all 30 frozen readings. These
groups assume the default ``recovery=0``. With ``recovery=2``, ``active`` also counts the two
recovery steps, so a complete window gives 32 active readings. Keep every pair in the mean,
including episodes that ended before step 60.

Faults apply in list order after noise to the floating-point ``policy`` tensor, including the
terminal observation in ``extras["final_obs"]`` when enabled. Critic observations stay unchanged.
Terminal capture reuses frozen readings without starting a freeze in a continuing environment.
Inspect ``env.unwrapped.observation_fault_model.active`` during the rollout to see which faults are
active in each environment without passing that information to the policy. The model's
``episode_count``, ``onset`` and ``duration`` properties return independent snapshots.

For ``bias_drift``, the bias grows linearly by a fixed, signed ``magnitude`` per control step.
For example, a magnitude of 0.1 adds 0.1 at onset, then 0.2 and 0.3 on the next two steps.
Only the timing can be random. A persistent drift continues to grow until reset.

For intermittent faults, use inclusive ranges such as ``onset=(30, 90)`` and ``duration=(10, 30)``.
The seed, environment ID and episode number determine each draw, so resetting other environments
does not change it. Setting ``log_dir`` writes the specification and one record per nonempty reset
batch to ``observation_faults.jsonl``. In the nominal run, each reset record lists the environments
that reset, their episode numbers and empty timing lists. Recording copies data to the host at reset.
Each record's ``restart`` count starts at zero for a new model and increases on every explicit
``env.reset(seed=...)``. Reusing the same seed reproduces the schedules with a distinct restart
number. Ordinary resets leave that number unchanged.


In this tutorial, we learnt how to create a direct workflow task environment for reinforcement learning. We declared
the scene in configuration and extended the base environment with actions, dones, reset, reward, and observation
functions.

While it is possible to manually create an instance of :class:`~isaaclab.envs.DirectRLEnv` class for a desired task,
this is not scalable as it requires specialized scripts for each task. Thus, we exploit the
:meth:`gymnasium.make` function to create the environment with the gym interface. We will learn how to do this
in the next tutorial.
