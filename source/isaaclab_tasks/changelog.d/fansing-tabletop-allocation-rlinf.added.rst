* Added :meth:`~isaaclab_tasks.contrib.heterogeneous_tasks.mdp.reset_tabletop.recorded_tasks`, which returns the
  last reset of ``IsaacContrib-TableTop-PickPlace-Franka`` worlds as records of their objects, table, start poses
  and instruction. :meth:`~isaaclab_tasks.contrib.heterogeneous_tasks.mdp.reset_tabletop.set_task` accepts such a
  record in place of a task family and replays it on any world. Resets that request no record are unchanged.
* Added the RLinf configuration ``rlinf_pi05_tabletop_pick_place_ppo_cfg``, which post-trains the pi0.5 DROID
  joint-position policy on ``IsaacContrib-TableTop-PickPlace-Franka`` with PPO.
