* Changed the MDP2 Reach tasks to raise their motion penalties with a ``step_threshold`` curriculum that scales the
  rewards, in each world at its first reset after 4500 steps, instead of overwriting the reward weights of every world.
