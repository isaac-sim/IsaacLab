* **Breaking:** Replaced the Lift task's ``adr_progress`` quantity with ``adr_fraction``, logged as ``Curriculum/adr``.
* **Breaking:** Moved ``survival`` from the locomotion tasks' ``mdp`` to :data:`isaaclab_experimental.mdp2.mdp.survival`.
* **Breaking:** Replaced the Reach task's ``action_rate_scale`` and ``joint_vel_scale`` quantities with
  ``action_rate_weight`` and ``joint_vel_weight``, the weights of their penalties, logged as MDP1's
  ``Curriculum/action_rate`` and ``Curriculum/joint_vel``. The penalties have a weight of 1.0 and these as scales.
* **Breaking:** Changed ``Isaac-Lift-Franka-MDP2`` to lift one cube, observed through its pose, from a reset bank
  without clearance checks, and to train for 2000 iterations. The heterogeneous objects, their point clouds and the
  clearance checks of the reset bank are now ``Isaac-Lift-KukaAllegro-MDP2``'s own.
* **Breaking:** Moved the lift tasks' start-state terms and clearance criteria to their ``reset`` module, and the point
  cloud sampling to their ``mdp`` module. ``object_quat_b`` is now ``object_pose_b``, the object's position and
  orientation, and ``object_ee_distance`` takes an ``offset`` in the bodies' frames and a ``no_contact_scale``.
