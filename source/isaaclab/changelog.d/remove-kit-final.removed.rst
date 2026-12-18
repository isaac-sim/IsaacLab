* **Breaking:** Removed the RMPflow controller: :class:`~isaaclab.controllers.rmp_flow.RmpFlowController`,
  :class:`~isaaclab.controllers.rmp_flow_cfg.RmpFlowControllerCfg`, the ``isaaclab.controllers.config.rmp_flow``
  configs (``FRANKA_RMPFLOW_CFG``, ``GALBOT_LEFT_ARM_RMPFLOW_CFG``, ``GALBOT_RIGHT_ARM_RMPFLOW_CFG``,
  ``AGIBOT_LEFT_ARM_RMPFLOW_CFG``, ``AGIBOT_RIGHT_ARM_RMPFLOW_CFG``, ``ISAACLAB_NUCLEUS_RMPFLOW_DIR``),
  :class:`~isaaclab.envs.mdp.actions.rmpflow_actions_cfg.RMPFlowActionCfg`,
  :class:`~isaaclab.envs.mdp.actions.rmpflow_task_space_actions.RMPFlowAction` and the ``resolve_rmpflow_path``,
  ``find_lula_prebundle_dir`` and ``import_lula`` helpers of :mod:`isaaclab.controllers.utils`.
  Use differential IK for new tasks. Run existing RMPflow workflows on Isaac Lab 3.1.
* **Breaking:** Removed USD-to-URDF conversion for the Pink IK controller: ``convert_usd_to_urdf`` and the
  ``usd_path`` and ``urdf_output_dir`` fields of :class:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg`.
  Export a matching URDF before launch and set ``urdf_path``. Regenerate it after changing the USD kinematics.
* **Breaking:** Removed the Replicator events :class:`~isaaclab.envs.mdp.events.randomize_visual_texture_material` and
  :class:`~isaaclab.envs.mdp.events.randomize_visual_color`. Keep Isaac Lab 3.1 for Replicator
  color and texture workflows. Visual material randomization has different semantics.
* **Breaking:** Removed the Kit fallback for URDF conversion in ``scripts/tools/convert_instanceable.py``.
  Install the ``importers`` extra for URDFs. Mesh conversion continues to use trimesh.
