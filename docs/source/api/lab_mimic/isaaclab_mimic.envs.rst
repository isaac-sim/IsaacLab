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
