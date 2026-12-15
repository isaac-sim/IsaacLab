* Added :attr:`~isaaclab.assets.BaseArticulation.is_floating_base`, true when the root joint is free or absent.
* Added :func:`~isaaclab.sim.schemas.normalize_physx_articulation_roots` to check that the PhysX parser loads root
  joints as Newton does: it warns about each one it loads differently, or, with ``strict``, moves the root schema off
  a fixed root joint's body onto the joint and rejects the root joints it cannot fix. Added
  :func:`~isaaclab.sim.schemas.normalize_spawned_articulation_roots` to run it once on each prim an
  articulation's spawner authored.
* Added an optional ``new_root`` to :meth:`~isaaclab.physics.PhysicsManager.relocate_articulation_root`, the prim the
  root schemas move to.
* Added :attr:`~isaaclab.assets.ArticulationCfg.strict_root_matching` to make PhysX and OVPhysX load the root joints
  as Newton does, or raise. By default, they load them as authored and warn about each difference.
