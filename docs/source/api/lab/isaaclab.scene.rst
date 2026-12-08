isaaclab.scene
==============

.. automodule:: isaaclab.scene

  .. rubric:: Classes

  .. autosummary::

    InteractiveScene
    InteractiveSceneCfg
    CollisionGroupCfg

interactive Scene
-----------------

.. autoclass:: InteractiveScene
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: InteractiveSceneCfg
    :members:
    :exclude-members: __init__

.. autoclass:: CollisionGroupCfg
    :members:
    :exclude-members: __init__

Collision relationships
-----------------------

Declare collider relationships in ``InteractiveSceneCfg.collision_filter``. Selectors match the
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

The scene passes these declarations to its ``ClonePlan``. Each physics backend applies them during
assembly, before the native simulation is constructed. Standalone workflows can pass the same
validated dictionary to ``ReplicateSession``, ``clone_plan_from_env_0``, or ``make_clone_plan``.

World isolation is separate: ``scene_cfg.clone_cfg.isolate_environments`` defaults to ``True``.
Shared assets remain available to all worlds. Newton requires world isolation; put interacting
assets in one world. OVPhysX keeps native clone IDs for isolation-only scenes, including
heterogeneous scenes. Explicit groups and existing authored USD groups require full-stage import;
this path does not support shared OVStage rendering and can cost more than native cloning.
