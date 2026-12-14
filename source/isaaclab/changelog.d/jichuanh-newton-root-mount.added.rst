* Added :attr:`~isaaclab.assets.BaseArticulation.is_floating_base`, true when the root joint is free or absent.
* Added :func:`~isaaclab.sim.schemas.articulation_roots.normalize_physx_articulation_roots` to make the PhysX parser
  load root joints as the articulation root definition does: it moves the root schema off a fixed root joint's body
  onto the joint, and rejects the root joints it cannot fix. Added
  :func:`~isaaclab.sim.schemas.articulation_roots.normalize_spawned_articulation_roots` to run it once on each prim an
  articulation's spawner authored.
* Added an optional ``new_root`` to :meth:`~isaaclab.physics.PhysicsManager.relocate_articulation_root`, the prim the
  root schemas move to.
