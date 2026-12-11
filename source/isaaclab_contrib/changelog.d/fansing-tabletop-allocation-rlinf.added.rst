* Added the RLinf environment of ``IsaacContrib-TableTop-PickPlace-Franka`` for DROID joint-position policies such
  as pi0.5 (:mod:`isaaclab_contrib.rl.rlinf.tabletop_pick_place`): every world follows the instruction sampled at
  its reset, a success pays a reward of one, and an episode that ends inside an action chunk hands RLinf the
  observations of its last step.
