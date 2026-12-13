:orphan:

.. _tutorial-interact-surface-gripper:

Interacting with a surface gripper
==================================

.. currentmodule:: isaaclab


Isaac Lab can operate Newton suction tools.

Scene-owned grippers
~~~~~~~~~~~~~~~~~~~~

Declare :class:`~isaaclab.assets.SurfaceGripperCfg` alongside the tool and payloads in an
:class:`~isaaclab.scene.InteractiveSceneCfg`.

Select a rigid tool body with ``prim_path`` and eligible payloads with ``target_prim_path``.
For acquisition, a payload must have one box collision shape. The tool's local +Z axis points
toward the payload, and ``tool_offset`` locates the pads relative to the tool body in meters.

.. code-block:: python

   from isaaclab.assets import SurfaceGripperCfg
   from isaaclab.scene import InteractiveSceneCfg
   from isaaclab.utils import configclass

   @configclass
   class SortingSceneCfg(InteractiveSceneCfg):
       suction = SurfaceGripperCfg(
           prim_path="{ENV_REGEX_NS}/Robot/.*/panda_hand",
           target_prim_path="{ENV_REGEX_NS}/Parcel.*",
           tool_offset=(0.0, 0.0, 0.105),
           pad_radius=0.012,
           pad_spacing=0.014,
       )

The example models four suction pads. Contact must be within 6 mm to acquire and
breaks at 25 mm. A single cup has four pads with a default limit of 4 N each.
With multiple cups, each pad's limit is ``pad_force_limit`` divided by the number of cups.
Increasing the limit for heavier payloads also increases pad stiffness and damping.

Access the configured gripper with ``scene["suction"]``. Commands above 0.3 close the gripper,
commands below -0.3 open it, and commands in between leave the enabled vacuum state as it is.
Measured state is -1 for open, 0 for closing, or 1 for sealed. The staged ``command`` and measured
``state`` are Warp arrays.

Stage commands with ``set_grippers_command_index()`` or ``set_grippers_command_mask()``, then apply
them with ``scene.write_data_to_sim()`` before stepping the simulation. Call ``scene.update(dt)``
after stepping. The scene also handles selected-environment resets. Manager-based tasks can
use :class:`~isaaclab.envs.mdp.actions.SurfaceGripperBinaryActionCfg`, where negative policy
actions close the gripper and nonnegative actions open it.

For a runnable Newton MJWarp example, see :ref:`tutorial-conveyor-suction`. The interactive
pick-and-place demo also uses the gripper:

.. code-block:: bash

   uv run --extra teleop isaaclab demo pick-and-place --viz newton

Managed environments close the scene grippers automatically. In a standalone scene, call
``scene.close()`` before destroying the simulation. If the scene is inside an enclosing CUDA graph,
discard the graph before closing it. Custom ``SurfaceGripperCfg.class_type`` constructors continue
to receive the configuration argument. The scene passes its simulation context to the built-in factory.
