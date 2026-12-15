* Changed :class:`~isaaclab.assets.BaseArticulation` to define the root from the root joint, the same way on every
  backend: the root is the point the base (the first body) hangs from. A free root joint, or none, makes the root the
  base itself; any other root joint makes it the joint's world mount, which the joint coordinates do not move. A
  non-floating root has zero velocity, ignores root velocity writes, and reports its mount as its center-of-mass pose.
* Changed :meth:`~isaaclab.physics.PhysicsManager.relocate_articulation_root` to move the root schemas onto the root
  link's world fixed joint by default, where the PhysX parser fixes the base, and onto its parent only when it has none.
* **Breaking:** Changed :class:`~isaaclab.assets.BaseArticulation` to require
  :attr:`~isaaclab.assets.BaseArticulation.is_floating_base`: an articulation backend must implement it.
