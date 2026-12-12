* **Breaking:** Removed the Isaac Sim Kit integration from the tasks. The Kit-only
  ``randomize_visual_texture_material`` stack event and the visuomotor stack task's table and robot-arm texture
  randomization terms were removed, as were ``raise_if_surface_gripper_on_newton``,
  ``raise_if_surface_gripper_on_gpu`` and ``SURFACE_GRIPPER_PHYSX_CFG``.
* Removed the Kit Fabric ``use_fabric`` argument of :func:`~isaaclab_tasks.utils.parse_env_cfg`.
