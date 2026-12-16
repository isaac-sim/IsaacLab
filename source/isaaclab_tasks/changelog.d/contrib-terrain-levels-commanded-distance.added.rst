* Added the ``terrain_levels_commanded_distance`` curriculum term to the velocity-tracking MDP. It demotes a robot
  whose path is shorter than a fraction of the distance its commands asked for during the episode, instead of
  comparing its displacement with the last command times the maximum episode length as ``terrain_levels_vel`` does.
