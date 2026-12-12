* Added :mod:`isaaclab_experimental.mdp2.usd_layout`, whose :func:`~isaaclab_experimental.mdp2.usd_layout.usd_layout`
  brings the rigid bodies of a USD file into every world as a task part, resets them to layouts that the reference
  solver of the file's randomization contract (``usd_randomizer``) solves at startup and caches, and draws the masses
  that the contract varies per world.
* Added :attr:`~isaaclab_experimental.mdp2.TaskCfg.scene`: scene entities that a task part brings, which
  :func:`~isaaclab_experimental.mdp2.compose` merges and :func:`~isaaclab_experimental.mdp2.rename` renames.
