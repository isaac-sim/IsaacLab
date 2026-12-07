* Added :attr:`~isaaclab_experimental.mdp2.Reward.scale`, a field of one value per world that multiplies the reward,
  so that a curriculum ramps a reward the way it scales observation noise, and
  :data:`~isaaclab_experimental.mdp2.mdp.interpolate`, which ramps a value with a curriculum. The
  :data:`~isaaclab_experimental.mdp2.mdp.difficulty_scheduler` also keeps its ``fraction``, the mean difficulty over
  ``max_difficulty`` before ``min_progress`` holds it back, as MDP1's ``difficulty_frac``.
* Added :data:`~isaaclab_experimental.mdp2.steps`, the control steps since the MDP started, which resets keep, and
  :data:`~isaaclab_experimental.mdp2.mdp.step_threshold`, a reset event whose ``fraction`` turns from 0 to 1 at each
  world's first reset after a number of steps, like MDP1's ``modify_reward_weight``.
