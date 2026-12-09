* **Breaking:** Replaced the Lift task's ``adr_progress`` quantity with ``adr_fraction``, logged as ``Curriculum/adr``.
* **Breaking:** Moved ``survival`` from the locomotion tasks' ``mdp`` to :data:`isaaclab_experimental.mdp2.mdp.survival`.
* **Breaking:** Replaced the Reach task's ``action_rate_scale`` and ``joint_vel_scale`` quantities with
  ``action_rate_weight`` and ``joint_vel_weight``, the weights of their penalties, logged as MDP1's
  ``Curriculum/action_rate`` and ``Curriculum/joint_vel``. The penalties have a weight of 1.0 and these as scales.
