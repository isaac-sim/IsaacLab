isaaclab.scene
==============

.. automodule:: isaaclab.scene

  .. rubric:: Classes

  .. autosummary::

    InteractiveScene
    InteractiveSceneCfg

interactive Scene
-----------------

.. autoclass:: InteractiveScene
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: InteractiveSceneCfg
    :members:
    :exclude-members: __init__

.. _scene-collision-relationships:

Collision relationships
-----------------------

Declare collider relationships in ``InteractiveSceneCfg.collision_filter`` with
:class:`~isaaclab.physics.CollisionGroupCfg`, also exported from :mod:`isaaclab.scene`. Selectors match the
entire collider path; selecting a container does not implicitly select its descendants. Use
``/.*`` explicitly when a group should include all colliders beneath an asset::

    from isaaclab.scene import CollisionGroupCfg

    scene_cfg.collision_filter = {
        "robot": CollisionGroupCfg(
            prim_path_exprs=(r"{ENV_REGEX_NS}/Robot/.*",), filtered_groups=("support",)
        ),
        "object": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Object/.*",)),
        "support": CollisionGroupCfg(prim_path_exprs=(r"{ENV_REGEX_NS}/Support/.*",)),
    }

Here the robot and object can collide, and the object and support can collide, but the robot and
support cannot. Filtering is symmetric: either group's denial disables the pair. Set
``invert_filtered_groups=True`` to interpret its named groups as an allow-list instead. Membership
in multiple groups still follows deny-wins semantics.

The scene passes these declarations directly to the physics backend during assembly, before the
native simulation is constructed. Standalone workflows can pass the same dictionary to
``ReplicateSession`` or ``replicate``. The ``ClonePlan`` describes topology and placement only.

Different worlds are isolated. Put interacting assets in one world; shared assets remain available
to all worlds.

.. attention::

    Any collision group leaves the native clone path on PhysX backends, even a single pair inside one
    robot, such as overlapping head and torso colliders. Isaac Sim PhysX parses every environment from
    USD instead of replicating natively, and OVPhysX imports the full stage, which does not support
    shared OVStage rendering. Startup is slower in both cases. Collision groups already authored in the
    assets have the same effect when the scene has more than one world. The backend logs a warning naming
    the cause. Newton keeps its native path and adds only filter pairs.

    With Newton's default MuJoCo contacts, every world uses the first world's filters, so selectors must
    select the same colliders in every world; environment-specific selectors raise an error. Set
    ``MJWarpSolverCfg(use_mujoco_contacts=False)`` to use them.
