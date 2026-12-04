* Added ``Isaac-Lift-SO101`` for commanded-position lifting of a 3 cm, 50 g cube with
  the SO-101 arm. It reuses the Core lift task's state and point-cloud observation histories,
  relative joint actions, reset-state bank and adaptive domain randomization, and gates the
  position progress and success rewards on contact with both the static and the moving jaw.
  Three quarters of the object resets are aligned pre-grasps between the open jaws. It runs on
  Newton MJWarp (default), Steel and Kamino, and on OvPhysX. Isaac Sim PhysX is not offered
  because its contact filter for the gripper link also matches the gripper joint. The RSL-RL
  agent trains for 2000 iterations, by which point every backend reaches 99% success.
* Added ``body_offsets`` and ``no_contact_scale`` parameters to
  :func:`isaaclab_tasks.core.lift.mdp.object_ee_distance` to measure reaching from grasp points
  away from the body origins and to set how much of the reward is paid without contact.
