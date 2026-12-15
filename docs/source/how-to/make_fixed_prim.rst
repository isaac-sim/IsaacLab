:orphan:

Making a physics prim fixed in the simulation
=============================================

.. currentmodule:: isaaclab

When a USD prim has physics schemas applied on it, it is affected by physics simulation.
This means that the prim can move, rotate, and collide with other prims in the simulation world.
However, there are cases where it is desirable to make certain prims static in the simulation world,
i.e. the prim should still participate in collisions but its position and orientation should not change.

The following sections describe how to spawn a prim with physics schemas and make it static in the simulation world.

Static colliders and fixed articulation roots use shared USD topology on PhysX and Newton.
Use the shared configurations below for these operations. Backend-specific solver settings are
covered in :ref:`asset-config-backends`.

Static colliders
----------------

Static colliders are prims that are not affected by physics but can collide with other prims in the simulation world.
These don't have any rigid body properties applied on them. However, this also means that they can't be accessed
using the physics tensor API (i.e., through the :class:`assets.RigidObject` class).

For instance, to spawn a sphere static in the simulation world, the following code can be used:

.. code-block:: python

    import isaaclab.sim as sim_utils

    sphere_spawn_cfg = sim_utils.SphereCfg(
        radius=0.15,
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
    )
    sphere_spawn_cfg.func(
        "/World/Sphere", sphere_spawn_cfg, translation=(0.0, 0.0, 2.0)
    )


Rigid object
------------

Rigid objects (i.e. object only has a single body) can be made static by setting the parameter
:attr:`sim.schemas.UsdPhysicsRigidBodyCfg.kinematic_enabled` as True. This will make the object
kinematic: its motion is prescribed by user code rather than integrated from gravity and
forces. Without prescribed motion, it stays fixed. It can still participate in collisions.

For instance, to spawn a sphere static in the simulation world but with rigid body schema on it,
the following code can be used:

.. code-block:: python

    import isaaclab.sim as sim_utils

    sphere_spawn_cfg = sim_utils.SphereCfg(
        radius=0.15,
        rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
        mass_props=sim_utils.MassCfg(mass=1.0),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(collision_enabled=True),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
    )
    sphere_spawn_cfg.func(
        "/World/Sphere", sphere_spawn_cfg, translation=(0.0, 0.0, 2.0)
    )


Articulation
------------

Fixing the root of an articulation requires having a fixed joint to the root rigid body link of the articulation.
This can be achieved by setting the spawner-level
:attr:`~isaaclab.sim.spawners.from_files.UsdFileCfg.fix_root_link` flag as True. Based on the value of
this parameter, the following cases are possible:

* If set to :obj:`None`, the root link is not modified.
* If the articulation already has a fixed root link, this flag will enable or disable the fixed joint.
* If the articulation does not have a fixed root link, this flag will create a fixed joint between the world
  frame and the root link, under a writable prim in the asset hierarchy.

For instance, to spawn an ANYmal robot and fix its base while leaving its joints movable, the following code can be used:

.. code-block:: python

    import isaaclab.sim as sim_utils
    from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

    anymal_spawn_cfg = sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/ANYbotics/ANYmal-C/anymal_c.usd",
        fix_root_link=True,
    )
    anymal_spawn_cfg.func(
        "/World/ANYmal", anymal_spawn_cfg, translation=(0.0, 0.0, 0.8), orientation=(0.0, 0.0, 0.0, 1.0)
    )


This creates a fixed joint between the world frame and the root link of the ANYmal robot.
The joint is authored under a writable prim; its exact path depends on the asset's root
and instancing layout. ``fix_root_link`` is consumed on this path regardless of whether
``articulation_props`` is set, empty, or carries other fragments.

.. _further-notes:

.. dropdown:: Articulation-root placement details

   Isaac Lab defines an articulation's root by its root joint, as Newton does. The base is the first body, which the
   root joint attaches to the world, and the root is the point the base hangs from: the base itself for a floating
   base (a free root joint, or none), the root joint's world mount for any other root joint (see
   :class:`~isaaclab.assets.BaseArticulation`).

   USD assets place the articulation root schema in one of the layouts below, where ``Robot`` is the asset prim and
   ``Body`` the link the articulation is meant to be rooted at. Newton finds the root link from the joint directions,
   as the body that is no joint's ``body1``, and reads the schema only to group the bodies into an articulation. The
   PhysX parser roots the articulation at the body or world joint that carries the schema, else at the link jointed
   to the world, else at the center of the joint graph.

   .. list-table::
      :header-rows: 1
      :widths: 35 15 50

      * - Layout
        - Base
        - Result
      * - 1. Schema on ``Body``, no world joint
        - Floating
        - Both backends root the articulation at ``Body`` when ``Body`` is the ``body0`` of its joints. Recommended
          for floating bases.
      * - 2. Schema on ``Robot``, a fixed joint from the world to ``Body``
        - Fixed
        - Both backends root the articulation at the fixed joint. Recommended for fixed bases.
      * - 3. Schema on ``Robot``, no world joint
        - Floating
        - The backends can pick different root links, see below.
      * - 4. Schema on ``Body``, a fixed joint from the world to ``Body``
        - Fixed
        - The PhysX parser would keep the base floating and simulate the fixed joint outside the articulation, so
          PhysX and OVPhysX move the schema onto the joint when they create the articulation (layout 5), and fix
          the base as Newton does.
      * - 5. Schema on the fixed joint from the world to ``Body``
        - Fixed
        - Both backends root the articulation at the joint.
      * - 6. A revolute, prismatic or other joint with DoFs from the world to ``Body``
        - Neither
        - Newton simulates the root joint as a regular joint. A PhysX articulation cannot keep its DoFs, so PhysX and
          OVPhysX raise an error. Fix a base body to the world and connect ``Body`` to it through that joint, as Isaac
          Lab's cartpole does with its rail.

   In layouts 2, 4 and 5, PhysX keeps ``Body`` where it is authored, while Newton places it at the fixed joint's
   world-side frame, which is relative to the prim on the world side, or to the world when the joint names none. PhysX
   and OVPhysX therefore raise an error unless the joint's frame on the ``Body`` side is the identity and ``Body`` sits
   at the world-side frame. A frame relative to the world does not move with the asset, so prefer the asset prim on
   the world side. With no prim on the world side and an identity frame there, Newton keeps ``Body`` where it is
   authored too, and no error is raised. In layout 5, setting
   :attr:`~isaaclab.sim.spawners.from_files.UsdFileCfg.fix_root_link` to False is not supported: it logs a warning
   and leaves the joint enabled. To obtain a floating base, author the asset without the world joint, or convert it
   with ``fix_base=False``.

   A root joint whose world side is a disabled or kinematic rigid body raises an error on PhysX and OVPhysX: the
   PhysX parser treats that body as the world, while Newton loads it as a body. Attach the joint to the world itself.

   In layout 3, Newton roots the articulation at the body that is no joint's ``body1``, while the PhysX parser picks
   the link whose longest joint path to the other links is shortest, and on a tie the one with more joints. The two
   can differ: the Humanoid-28 asset is rooted at ``pelvis`` on Newton and at ``torso`` on PhysX, 0.236 m apart, so
   the same root pose places the robot differently. To root a floating base at the same link on every backend, put
   the schema on that link and make it the ``body0`` of its joints (layout 1).

   Internally, when the parameter :attr:`~isaaclab.sim.spawners.from_files.UsdFileCfg.fix_root_link` is set to True,
   the world joint of the articulation is enabled, or, if there is none, a fixed joint is created between the world
   frame and the root rigid body link. If the root rigid body prim carries the articulation root properties, PhysX
   and OVPhysX then move them onto that joint (layout 5), so that the PhysX parser fixes the base.
