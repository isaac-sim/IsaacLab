* Added :func:`~isaaclab_experimental.mdp2.usd_layout.usd_layout`, a task part that brings a USD file's rigid bodies
  and articulations into every world and resets their poses and joint positions to layouts solved from the file's
  randomization contract.
* Added :attr:`~isaaclab_experimental.mdp2.TaskCfg.entities`, scene entities that a task part brings, which
  :func:`~isaaclab_experimental.mdp2.compose` merges and :func:`~isaaclab_experimental.mdp2.rename` renames.
