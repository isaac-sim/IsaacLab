* Added :class:`~isaaclab.visualizers.GhostController`, :class:`~isaaclab.visualizers.GhostLayout`, and
  :class:`~isaaclab.visualizers.GhostSlot`, which describe the slots of ghost environments independently of what drives
  them, :class:`~isaaclab.visualizers.CheckpointGhostController` for slots driven by policy checkpoints, and
  :class:`~isaaclab.envs.utils.ghost_sync.GhostSync`, which keeps ghost slices of one manager-based or direct
  environment on the reference slice's terrain, spawn state, and commands.
