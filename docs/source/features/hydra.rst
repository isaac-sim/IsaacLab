Hydra Configuration System
==========================

.. currentmodule:: isaaclab

Use `Hydra <https://hydra.cc/docs/intro/>`_ overrides to change task and agent
settings from the command line, without editing Python.

Append ``env.<path>=<value>`` for environment settings, such as
``env.actions.joint_effort.scale=10.0``. Use the ``agent`` prefix for training
settings, such as ``agent.seed=2024``.

Paths follow the configuration structure of each RL library. For example, RL-Games
uses ``agent.params.seed``; RSL-RL, skrl, and SB3 use ``agent.seed``.

For example:

.. tab-set::
    :sync-group: rl-train

    .. tab-item:: rsl_rl
        :sync: rsl_rl

        .. tab-set::

           .. tab-item:: uv (Recommended)

              .. code-block:: shell

                  uv run isaaclab train --rl_library rsl_rl --task=Isaac-Cartpole env.actions.joint_effort.scale=10.0 agent.seed=2024

    .. tab-item:: rl_games
        :sync: rl_games

        .. tab-set::

           .. tab-item:: uv (Recommended)

              .. code-block:: shell

                  uv run --extra rl-games isaaclab train --rl_library rl_games --task=Isaac-Cartpole env.actions.joint_effort.scale=10.0 agent.params.seed=2024

    .. tab-item:: skrl
        :sync: skrl

        .. tab-set::

           .. tab-item:: uv (Recommended)

              .. code-block:: shell

                  uv run --extra skrl isaaclab train --rl_library skrl --task=Isaac-Cartpole env.actions.joint_effort.scale=10.0 agent.seed=2024

    .. tab-item:: sb3
        :sync: sb3

        .. tab-set::

           .. tab-item:: uv (Recommended)

              .. code-block:: shell

                  uv run --extra sb3 isaaclab train --rl_library sb3 --task=Isaac-Cartpole env.actions.joint_effort.scale=10.0 agent.seed=2024

The above command will run training with the task ``Isaac-Cartpole`` without selecting a visualizer,
and set the ``env.actions.joint_effort.scale`` parameter to 10.0 and the ``agent.seed`` parameter to 2024.

.. note::

    To keep backwards compatibility, and to provide a more user-friendly experience, we have kept the old cli arguments
    of the form ``--param``, for example ``--num_envs``, ``--seed``, ``--max_iterations``. These arguments have precedence
    over the hydra arguments, and will overwrite the values set by the hydra arguments.


Modifying advanced parameters
-----------------------------

Callables
^^^^^^^^^

Use ``module:attribute_name`` to select a function or class. For example, in Cartpole:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py
    :language: python
    :start-at: class ObservationsCfg
    :end-at: policy: PolicyCfg = PolicyCfg()
    :emphasize-lines: 9

we could modify ``joint_pos_rel`` to compute absolute positions instead of relative positions with
``env.observations.policy.joint_pos_rel.func=isaaclab.envs.mdp:joint_pos``.

Setting parameters to None
^^^^^^^^^^^^^^^^^^^^^^^^^^

To set parameters to None, use the ``null`` keyword, which is a special keyword in Hydra that is automatically converted to None.
In the above example, we could also disable the ``joint_pos_rel`` observation by setting it to None with
``env.observations.policy.joint_pos_rel=null``.

Dictionaries
^^^^^^^^^^^^
Elements in dictionaries are handled as parameters in the hierarchy. For example, in the Cartpole environment:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_manager_env_cfg.py
    :language: python
    :start-at: reset_cart_position = EventTerm(
    :end-before: reset_pole_position = EventTerm(

the ``position_range`` parameter can be modified with ``env.events.reset_cart_position.params.position_range="[-2.0, 2.0]"``.
This example shows two noteworthy points:

- The value contains a space, so it must be enclosed in quotes for the shell.
- The parameter is a list while it is a tuple in the config. This is due to the fact that Hydra does not support tuples.


Modifying inter-dependent parameters
------------------------------------

Overrides do not recompute values derived earlier from other settings. Update
those dependent values too, unless the environment recomputes them at runtime.

For example, for the configuration of the Cartpole camera environment:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_camera_env_cfg.py
    :language: python
    :start-at: class CartpoleCameraEnvCfg(PresetCfg):
    :end-at: observation_space = [3, 96, 96]

The configuration declares the single-frame channel count and a default spatial size.
At environment initialization, ``CartpoleCameraEnv`` rebuilds ``observation_space`` from
the resolved camera: the default ``frame_stack=2`` expands channels, and height/width are
taken from ``scene.tiled_camera``. So
``env.scene.tiled_camera.width=128 env.scene.tiled_camera.height=128``
alone yields an effective stacked shape of ``[6,128,128]`` without also overriding
``env.observation_space``. The channel entry in ``observation_space`` must still match the
camera data type (for example ``[1, ...]`` with ``presets=depth``); presets already set this.

Class-body assignments are evaluated once at import time and do **not** track later
Hydra overrides unless runtime code explicitly rebuilds the dependent value, as this
camera environment does.

Similarly, the ``__post_init__`` method is not updated with the command line inputs. In the ``LocomotionVelocityRoughEnvCfg``, for example,
the post init update is as follows:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/velocity/velocity_env_cfg.py
    :language: python
    :start-at: class LocomotionVelocityRoughEnvCfg

Here, when modifying ``env.decimation`` or ``env.sim.dt``, the user needs to give the updated ``env.sim.render_interval``,
``env.scene.height_scanner.update_period``, and ``env.scene.contact_forces.update_period`` as input as well.


Custom Configuration Validation
--------------------------------

Configclass objects can define a ``validate_config()`` method to perform domain-specific
validation after all fields have been resolved. This hook is called automatically after preset
resolution and MISSING-field checks succeed, allowing you to catch invalid parameter
combinations early with clear error messages.

For example, the Franka reach configuration validates that its Newton IK action
preset is paired with a Newton physics configuration:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/reach/config/franka/franka_reach_env_cfg.py
    :language: python
    :start-at: def validate_config(self) -> None:
    :end-at: raise ValueError("The 'newton_ik' action preset requires a Newton physics preset.")

**When it runs:**

1. All ``MISSING`` fields are checked first — if any remain, ``TypeError`` is raised.
2. Only then is ``validate_config()`` called on every nested configclass and on the top-level config object
   (nested configs are validated before the configs that own them).
3. The hook should raise ``ValueError`` with a clear message and migration guidance.

**Common validation patterns:**

- Compatibility between independently selectable controllers, physics configurations, and renderers
- Renderer, camera data type, and feature extractor compatibility
- Numeric relationships or limits that cannot be expressed by field types alone


Preset System
-------------

For a user-focused introduction to choosing physics, rendering, and task
variants, start with :doc:`/source/concepts/backends_and_presets`. This section
covers the complete preset definition and resolution behavior.

The preset system lets you swap out entire config sections -- or individual scalar
values -- with a single command line argument. Instead of overriding individual
fields, you select a named preset that **completely replaces** the config section
(no field merging).

Presets are declared by subclassing :class:`~isaaclab_tasks.utils.hydra.PresetCfg`
or by using the :func:`~isaaclab_tasks.utils.hydra.preset` convenience factory. The
system recursively discovers all presets from nested configs automatically,
including presets inside dict-valued fields (e.g. ``actuators``).


Override Order
^^^^^^^^^^^^^^

The effective precedence, from lowest to highest, is:

1. **Defaults**: Each unresolved ``PresetCfg`` falls back to its ``default`` field.
2. **Typed and domain selections**: ``physics=newton_mjwarp`` selects physics while
   ``presets=rgb`` broadcasts a task-specific name to every matching config.
3. **Path selections**: ``env.sim.physics=newton_kamino`` targets one specific
   ``PresetCfg`` and takes precedence at that path.
4. **Playback**: The environment's ``play_mode()`` hook runs after preset selection,
   including any playback values.
5. **Scalar overrides**: ``env.sim.dt=0.001`` has the final say for an individual field.

If multiple broadcast names select different alternatives at the same active path,
resolution fails instead of silently choosing one.


Playback defaults
^^^^^^^^^^^^^^^^^

Tasks can declare playback values on individual fields, override ``play_mode()``
on the environment config, or use both.

For example, Lift can enable target visualization and change its material by
setting two fields on the command. The ``play`` values are selected automatically
during playback and stay out of the list of training presets.

.. code-block:: python

    object_pose = mdp.ObjectUniformPoseCommandCfg(
        debug_vis=preset(default=False, play=True),
        success_vis_material_name=preset(default=None, play="table_material"),
        # Other command settings omitted.
    )

To keep the same changes together on the environment config, override the hook.
Call ``super().play_mode()`` to keep the inherited scene and noise settings.

.. code-block:: python

    def play_mode(self):
        super().play_mode()
        self.commands.object_pose.debug_vis = True
        self.commands.object_pose.success_vis_material_name = "table_material"

When you use both, the hook sees the selected playback values. Explicit scalar
overrides such as ``env.scene.num_envs=7`` apply last. Set ``play_num_envs`` for
a task's default playback size and ``play_view`` for camera framing.

From Python, pass ``play_mode=True`` to ``parse_env_cfg`` or to ``resolve_presets``
on an unresolved config. Calling ``cfg.play_mode()`` directly runs only the hook.
The play command accepts ``--train_env_cfg`` to keep training defaults.


Defining Presets with PresetCfg
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Create a :class:`~isaaclab_tasks.utils.hydra.PresetCfg` subclass where each field
is a named alternative. The ``default`` field is the config used when no CLI
override is given:

.. code-block:: python

    from isaaclab.sim import SimulationCfg
    from isaaclab.utils import configclass
    from isaaclab_newton.physics import NewtonCfg
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_tasks.utils import PresetCfg

    @configclass
    class PhysicsPresetsCfg(PresetCfg):
        default: OvPhysxCfg = OvPhysxCfg()
        newton_mjwarp: NewtonCfg = NewtonCfg()

    @configclass
    class MyEnvCfg:
        sim: SimulationCfg = SimulationCfg(physics=PhysicsPresetsCfg())

Physics is owned by :class:`~isaaclab.sim.SimulationCfg`, so the preset's config
path is ``env.sim.physics``. For backend selection, prefer the typed selector:

.. code-block:: bash

    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole physics=newton_mjwarp

Use the path form ``env.sim.physics=newton_mjwarp`` only when you intentionally
want to replace that one preset node without selecting other matching task presets.

The ``default`` field can be set to ``None`` to make an optional feature that is
disabled unless explicitly selected:

.. code-block:: python

    @configclass
    class CameraSettingsCfg:
        width: int = 64
        height: int = 64

    @configclass
    class CameraPresetCfg(PresetCfg):
        default = None
        small: CameraSettingsCfg = CameraSettingsCfg()
        large: CameraSettingsCfg = CameraSettingsCfg(width=256, height=256)

    @configclass
    class SceneCfg:
        camera: CameraPresetCfg = CameraPresetCfg()

Here, ``env.scene.camera`` resolves to ``None`` by default. A registered task using
this config can activate the large camera with the path selector
``env.scene.camera=large``.


.. _hydra-backend-solver-presets:

Backend and Solver Presets
^^^^^^^^^^^^^^^^^^^^^^^^^^

Physics backend selection uses the same preset system. A task can define a
``PresetCfg`` whose entries replace the complete physics config:

The Cartpole task's definition is a maintained example:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_common.py
    :language: python
    :start-at: class CartpolePhysicsCfg(PresetCfg):
    :end-before: @configclass

The ``newton_mjwarp`` and ``newton_kamino`` entries both select the Newton physics backend because
both entries are :class:`~isaaclab_newton.physics.NewtonCfg` objects. The difference
is the solver configuration: ``newton_mjwarp`` uses
:class:`~isaaclab_newton.physics.MJWarpSolverCfg`, while Cartpole's ``newton_kamino``
preset uses :class:`~isaaclab_newton.physics.KaminoSCCSolverCfg`.

Kamino is therefore a solver preset, not a separate Isaac Lab backend. The same
Newton assets, sensors, renderers, and visualizers are used after the preset is
resolved. Kamino supports both Split Constraint Coupling (SCC) and the Proximal
Alternating Direction Method of Multipliers (P-ADMM) for constrained rigid
multi-body dynamics.

.. note::

    Kamino requires assets with a compatible model structure. Assets that work with the
    MuJoCo-Warp or PhysX presets may still require model-structure updates before
    they work with ``physics=newton_kamino``.

.. code-block:: bash

    # Preferred: select and validate a physics preset by type
    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole physics=newton_kamino

    # Advanced: replace only the physics config at this path
    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole env.sim.physics=newton_kamino

Backend support is task-specific and changes as tasks are validated. Use the task's
``--help`` output as the source of truth. Passing ``physics=newton_kamino`` to a
task that does not advertise it fails; it does not add a Kamino configuration to
that task.

.. note::

    The Cartpole (including the MDP2 and Camera variants), Ant, multi-agent Pendulum,
    Fourbar Pole, and DR Legs presets moved from P-ADMM to SCC without renaming
    ``newton_kamino``.
    Fourbar Pole and DR Legs also use SCC when no physics preset is specified.
    Revalidate policies trained with the previous solver. For exact reproduction,
    use the Isaac Lab and Newton revisions from the original run. New custom
    configurations can still select P-ADMM with
    :class:`~isaaclab_newton.physics.KaminoPADMMSolverCfg`.

    DR Legs now uses the asset's 3.1 N·m driven-joint effort limit under Kamino.
    To compare capped and uncapped effort under SCC, append
    ``env.scene.robot.actuators.driven_joints.joint_effort_limit=1e309`` to a DR
    Legs run with ``physics=newton_kamino``. The numeric literal resolves to
    positive infinity; a bare ``inf`` is read as a string by task composition.
    This override only restores uncapped effort; it does not restore P-ADMM.


Inline Presets with preset()
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For simple values (scalars, lists) that don't warrant a full subclass, use the
:func:`~isaaclab_tasks.utils.hydra.preset` factory. It dynamically creates a
``PresetCfg`` instance from keyword arguments:

.. code-block:: python

    from isaaclab_tasks.utils.hydra import preset

    # Scalar preset -- no boilerplate subclass
    self.scene.robot.actuators["legs"].armature = preset(
        default=0.0, newton_mjwarp=0.01, ovphysx=0.0
    )

This creates the same fields as a ``PresetCfg`` subclass. The ``default`` argument
is required.

``preset()`` works for any value type -- scalars, lists, or even config
instances:

.. code-block:: python

    # Resolution preset on a camera config field
    width = preset(default=64, res128=128, res256=256)

    # List preset for camera data types
    @configclass
    class DataTypeCfg(PresetCfg):
        default: list = ["rgb"]
        depth: list = ["depth"]
        albedo: list = ["albedo"]

Use ``preset()`` when the definition fits on a single line. Use a
``PresetCfg`` subclass when the options are verbose enough to benefit from
type annotations and multiline formatting.

The preset system discovers ``preset()`` values anywhere in the config tree,
including inside dict-valued fields such as ``actuators``:

.. code-block:: bash

    # Select MJWarp physics and all matching dependent alternatives
    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Velocity-Rough-AnymalC physics=newton_mjwarp

The typed ``physics=`` selector uses broadcast resolution for the selected name,
so matching task-specific alternatives such as this armature value are updated too.
It additionally verifies that the name resolved a physics configuration; the free-form
``presets=`` selector does not provide that type check.


Typed Preset Selectors
^^^^^^^^^^^^^^^^^^^^^^

The preset CLI layer recognizes four ``key=value`` tokens (no leading dashes)
that can be appended to any training or play script command:

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Token
     - Effect
   * - ``physics=NAME``
     - Typed selector for :class:`~isaaclab.physics.PhysicsCfg` variants
   * - ``renderer=NAME``
     - Typed selector for :class:`~isaaclab.renderers.renderer_cfg.RendererCfg` variants
   * - ``visualizer=NAME[,NAME,...]``
     - Selects the :class:`~isaaclab.visualizers.VisualizerBackendCfg` backend of each configured viewer (``none`` disables viewers)
   * - ``presets=NAME[,NAME,...]``
     - Broadcast: applied to every matching :class:`~isaaclab_tasks.utils.hydra.PresetCfg` in the config tree

The typed selectors use the same broadcast resolution as ``presets=``. This means
``physics=newton_mjwarp`` can also update dependent task presets with the same name,
such as actuator or event settings. They are not interchangeable, however: a typed
selector must resolve at least one config of its declared type or it raises an error.
Use ``physics=`` and ``renderer=`` for backend choices, and reserve ``presets=`` for
task-specific modes.

**Common physics preset names** (only when advertised by the task):

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Name
     - Backend
   * - ``physx``
     - Another name for ``ovphysx``, used when the preset declares no ``physx`` field
   * - ``newton_mjwarp``
     - Newton physics with the MuJoCo-Warp solver
   * - ``newton_kamino``
     - Newton physics with the Kamino solver (selected tasks — see :ref:`hydra-backend-solver-presets`)
   * - ``ovphysx``
     - Concrete OvPhysX configuration for supported kit-less tasks

**Common renderer preset names** (when provided by
:class:`~isaaclab_tasks.utils.presets.MultiBackendRendererCfg`):

.. list-table::
   :widths: 30 70
   :header-rows: 1

   * - Name
     - Renderer
   * - ``rtx``
     - OVRTX renderer
   * - ``newton_warp``
     - Newton Warp renderer
   * - ``newton_optix``
     - Newton OptiX renderer for RTX GPUs; requires the ``optix`` extra
   * - ``ovrtx``
     - Concrete OVRTX renderer for supported kit-less tasks

The implicit ``default`` field is task-specific and is intentionally omitted from
``--help``. Do not infer a task's default backend from these conventional names;
inspect its help output or configuration.

Domain presets (observation modes, camera configurations, etc.) are task-specific.
Pass ``--task=<task-name> --help`` to a training command to see all presets available
for that task, grouped by selector type.

For reinforcement-learning tasks, preset resolution composes the registered
environment and agent configurations as sibling roots. A library's canonical
``<library>_cfg_entry_point`` may therefore return a root-level ``PresetCfg`` with
the same alternative names as the environment. A broadcast such as
``presets=resnet18`` selects ``resnet18`` in both roots in one resolution pass:

.. tab-set::

   .. tab-item:: uv (Recommended)

      .. code-block:: bash

          uv run isaaclab train --rl_library rsl_rl \
               --task Isaac-Cartpole-Camera presets=resnet18

This is the preferred way to keep an environment-coupled policy shape, such as a
feature extractor or action-space head, aligned with the selected environment. It
does not require a preset-specific registry entry or rewrite ``--agent``.

Independent training recipes remain explicit agent choices. A task may select an
alternate agent for symmetry, recurrence, distillation, or another algorithm
without changing its environment preset.

Preset-specific agent entry points and registry-side preset-to-agent maps are not
part of this model. Use the canonical entry point and select its variant with
``presets=``. For older SKRL runs whose manifest or directory encoded a
configuration-key suffix instead of ``agent.class`` as the algorithm, pass the
checkpoint path explicitly instead of using automatic ``latest`` or ``best``
discovery.

.. note::

    Legacy aliases ``newton`` → ``newton_mjwarp`` and ``kamino`` → ``newton_kamino``
    are still accepted but emit a :class:`FutureWarning`. The renderer alias
    ``ovrtx_renderer`` → ``ovrtx`` behaves the same way. Prefer the canonical names.


Using Presets
^^^^^^^^^^^^^

**Typed selectors** -- preferred form for physics and renderer backends:

.. code-block:: bash

    # Switch to Newton MuJoCo-Warp physics
    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Velocity-Rough-AnymalC physics=newton_mjwarp

    # Switch to Newton renderer for camera environments
    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole-Camera-Direct renderer=newton_warp

    # Combine typed selectors with a task-specific observation preset
    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole-Camera-Direct \
        physics=newton_mjwarp renderer=newton_warp presets=rgb

**Path presets** -- select a specific preset for one config path:

.. code-block:: bash

    # Replace only this task's physics preset node
    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole env.sim.physics=newton_kamino

**Domain presets** -- broadcast a task-specific name everywhere it exists:

.. code-block:: bash

    # Keep the observation pipeline and camera data type in sync
    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole-Camera presets=depth

**Multiple domain presets** -- apply several non-conflicting task choices:

.. code-block:: bash

    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Lift-KukaAllegro-Camera presets=duo_camera,rgb128

The KukaAllegro ``-Camera`` tasks default to a single camera and the matching
RSL-RL CNN actor. ``presets=duo_camera`` switches both the camera rig and actor
inputs; the critic continues to use state observations.

**Combined** -- typed selectors, a domain preset, and a scalar override:

.. code-block:: bash

    uv run isaaclab train --rl_library rsl_rl \
        --task Isaac-Cartpole-Camera \
        physics=newton_mjwarp renderer=newton_warp presets=rgb \
        env.sim.dt=0.002


Global Preset Conflict Detection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If two global presets both match the same config path, an error is raised
so the ambiguity is caught early:

.. code-block:: text

    ValueError: Conflicting global presets: 'foo' and 'bar'
                both define preset for 'env.events'


Real-World Example
^^^^^^^^^^^^^^^^^^

The ANYmal-C locomotion environment inherits its physics presets from the base
velocity configuration:

.. literalinclude:: ../../../source/isaaclab_tasks/isaaclab_tasks/core/velocity/velocity_env_cfg.py
    :language: python
    :start-at: class RoughPhysicsCfg(PresetCfg):
    :end-at: default = newton_mjwarp

An explicit ``physics=newton_mjwarp`` resolves the physics config and every active
dependent alternative with that name. The typed selector also verifies that a
physics preset was actually selected.

.. code-block:: bash

    uv run isaaclab train --rl_library rsl_rl \
        --task IsaacContrib-Velocity-Rough-AnymalC physics=newton_mjwarp

Without a selector, each ``PresetCfg`` independently uses its own ``default``;
the name of a default alternative is not broadcast to other preset nodes.


Summary
^^^^^^^

.. list-table::
   :widths: 25 35 40
   :header-rows: 1

   * - Override Type
     - Syntax
     - Effect
   * - Scalar
     - ``env.sim.dt=0.001``
     - Modify single field
   * - Path preset
     - ``env.sim.physics=newton_kamino``
     - Replace entire section
   * - Domain preset
     - ``presets=rgb``
     - Apply a task-specific name everywhere matching
   * - Typed physics selector
     - ``physics=newton_mjwarp``
     - Select a physics variant, update matching dependent presets, and require a typed match
   * - Typed renderer selector
     - ``renderer=newton_warp``
     - Select a renderer variant and require a typed match
   * - Combined
     - ``physics=newton_mjwarp renderer=newton_warp presets=rgb env.sim.dt=0.001``
     - Typed selectors + domain preset + scalar override
