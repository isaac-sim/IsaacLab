isaaclab_mimic.envs
===================

.. include:: /source/features/imitation-learning/_mimic_deprecation.include

.. automodule:: isaaclab_mimic.envs

  .. rubric:: Classes

  .. autosummary::

    franka_stack_ik_rel_mimic_env.FrankaCubeStackIKRelMimicEnv
    franka_stack_ik_rel_mimic_env_cfg.FrankaCubeStackIKRelMimicEnvCfg
    franka_stack_ik_abs_mimic_env.FrankaCubeStackIKAbsMimicEnv
    franka_stack_ik_abs_mimic_env_cfg.FrankaCubeStackIKAbsMimicEnvCfg
    agibot_place_toy2box_ik_rel_mimic_env_cfg.IKAgibotPlaceToy2BoxMimicEnvCfg
    agibot_place_upright_mug_ik_rel_mimic_env_cfg.IKAgibotPlaceUprightMugMimicEnvCfg
    galbot_left_stack_ik_mimic_env_cfg.IKGalbotLeftArmGripperCubeStackRelMimicEnvCfg
    galbot_left_stack_ik_mimic_env_cfg.IKGalbotLeftArmGripperCubeStackAbsMimicEnvCfg
    galbot_stack_ik_rel_mimic_env.IKGalbotCubeStackRelMimicEnv
    galbot_stack_ik_abs_mimic_env.IKGalbotCubeStackAbsMimicEnv
    galbot_suction_stack_ik_mimic_env_cfg.IKGalbotRightArmSuctionCubeStackRelMimicEnvCfg
    galbot_suction_stack_ik_mimic_env_cfg.IKGalbotRightArmSuctionCubeStackAbsMimicEnvCfg
    pick_place_mimic_env.PickPlaceRelMimicEnv
    pick_place_mimic_env.PickPlaceAbsMimicEnv

Franka Environments
-------------------

Franka Cube Stack IK Rel Mimic Env
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: isaaclab_mimic.envs.franka_stack_ik_rel_mimic_env.FrankaCubeStackIKRelMimicEnv
  :members:
  :inherited-members:
  :show-inheritance:

Franka Cube Stack IK Rel Mimic Env Cfg
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: isaaclab_mimic.envs.franka_stack_ik_rel_mimic_env_cfg.FrankaCubeStackIKRelMimicEnvCfg
  :members:
  :inherited-members:
  :show-inheritance:

Franka Cube Stack IK Abs Mimic Env
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: isaaclab_mimic.envs.franka_stack_ik_abs_mimic_env.FrankaCubeStackIKAbsMimicEnv
  :members:
  :inherited-members:
  :show-inheritance:

Franka Cube Stack IK Abs Mimic Env Cfg
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: isaaclab_mimic.envs.franka_stack_ik_abs_mimic_env_cfg.FrankaCubeStackIKAbsMimicEnvCfg
  :members:
  :inherited-members:
  :show-inheritance:

Pick Place Environments
-----------------------

AgiBot Toy and Mug Placement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Record the toy task with the right arm and the mug task with the left arm. Both use three
translation increments in metres, three axis-angle increments in radians and one gripper
command. Annotation uses the scaled and clipped wrist command. The per-axis translation
limits are 25 mm for the toy and 18 mm for the mug. The toy also limits each rotation
component to 0.12 rad.

.. autoclass:: isaaclab_mimic.envs.agibot_place_toy2box_ik_rel_mimic_env_cfg.IKAgibotPlaceToy2BoxMimicEnvCfg
    :members:

.. autoclass:: isaaclab_mimic.envs.agibot_place_upright_mug_ik_rel_mimic_env_cfg.IKAgibotPlaceUprightMugMimicEnvCfg
    :members:

Pick Place Rel Mimic Env
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: isaaclab_mimic.envs.pick_place_mimic_env.PickPlaceRelMimicEnv
  :members:
  :inherited-members:
  :show-inheritance:

Pick Place Abs Mimic Env
~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: isaaclab_mimic.envs.pick_place_mimic_env.PickPlaceAbsMimicEnv
  :members:
  :inherited-members:
  :show-inheritance:


Galbot Environments
-------------------

Galbot Left Arm with a Parallel Gripper
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Record and annotate on ``Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel-Mimic-v0``.
The keyboard and SpaceMouse send three translation and three axis-angle increments,
followed by one gripper command. Use these recordings to generate demonstrations on
``Isaac-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Abs-Mimic-v0``. This generation-only task
takes XYZ, an XYZW quaternion and the gripper command.

.. autoclass:: isaaclab_mimic.envs.galbot_left_stack_ik_mimic_env_cfg.IKGalbotLeftArmGripperCubeStackRelMimicEnvCfg
    :members:

.. autoclass:: isaaclab_mimic.envs.galbot_left_stack_ik_mimic_env_cfg.IKGalbotLeftArmGripperCubeStackAbsMimicEnvCfg
    :members:

Galbot Right Arm Suction with Differential IK
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Record and annotate on ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Rel-Mimic``.
Each relative action has six pose increments followed by suction. Use this dataset to generate
absolute targets on ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-IK-Abs-Mimic``.
Absolute actions contain XYZ, an XYZW quaternion and suction. Replay with ``--task`` only
when the recorded and target layouts match.

.. autoclass:: isaaclab_mimic.envs.galbot_stack_ik_rel_mimic_env.IKGalbotCubeStackRelMimicEnv
    :members:

.. autoclass:: isaaclab_mimic.envs.galbot_stack_ik_abs_mimic_env.IKGalbotCubeStackAbsMimicEnv
    :members:

.. autoclass:: isaaclab_mimic.envs.galbot_suction_stack_ik_mimic_env_cfg.IKGalbotRightArmSuctionCubeStackRelMimicEnvCfg
    :members:

.. autoclass:: isaaclab_mimic.envs.galbot_suction_stack_ik_mimic_env_cfg.IKGalbotRightArmSuctionCubeStackAbsMimicEnvCfg
    :members:
