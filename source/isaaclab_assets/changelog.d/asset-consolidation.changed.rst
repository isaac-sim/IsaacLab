* Changed :data:`~isaaclab_assets.robots.flexiv.FLEXIV_RIZON4S_GRAV_GRIPPER_CFG` to weld the Grav gripper asset
  onto the Rizon 4s arm asset at spawn time instead of loading a combined copy of both.
* Changed :data:`~isaaclab_assets.robots.kuka_allegro.KUKA_ALLEGRO_CFG` to weld the Allegro hand asset onto the
  Kuka LBR iiwa 7 arm asset at spawn time instead of loading a combined copy of both. The finger links use Wonik's masses.
* Changed :data:`~isaaclab_assets.robots.unitree.H2_CFG` and :data:`~isaaclab_assets.robots.unitree.H2_SHARPA_CFG`
  to weld hands onto one H2 body asset at spawn time: Unitree's end pieces
  (:data:`~isaaclab_assets.robots.unitree.H2_STOCK_HANDS`) or Sharpa's own Sharpa Wave hand models
  (:data:`~isaaclab_assets.robots.unitree.H2_SHARPA_HANDS`). The Sharpa hands nest under ``Hand_left`` and
  ``Hand_right`` and use the ``Elastomer=merged`` variant to combine pad and fingertip mass into each distal link.
  The wrist pitch joints sit where Unitree's corrected URDF places them, 41 mm further along the forearm.
* **Breaking:** Changed :data:`~isaaclab_assets.robots.franka.FRANKA_ROBOTIQ_GRIPPER_CFG` to weld the official Robotiq
  2F-85 to the consolidated Franka arm. Update gripper prim paths from ``Robot/Gripper/Robotiq_2F_85`` to
  ``Robot/Gripper``. The gripper sits 11 mm from the flange (was 18 mm), the thickness of Robotiq's coupling. The two
  inner fingers keep Lab's physics material override.
* Changed the Unitree G1 Inspire configuration to weld the official Inspire hands onto the consolidated G1 29 DOF base.
* Switched the fixed-base Unitree G1 configuration to the consolidated G1 and Dex3 hands.
* Restored the dark Healthcare Dex3 hand albedo in the Assemble Trocar robot configuration.
* Changed :data:`~isaaclab_assets.robots.universal_robots.UR10_CFG`,
  :data:`~isaaclab_assets.robots.universal_robots.UR10_LONG_SUCTION_CFG` and
  :data:`~isaaclab_assets.robots.universal_robots.UR10_SHORT_SUCTION_CFG` to load one UR10 asset and select the
  suction gripper with its ``Gripper`` variant (``none`` by default, ``long_suction``, ``short_suction``). The arm follows
  Universal Robots' published values: elbow limits of ±180°, the link masses, centers of mass and inertias of UR's
  ``physical_parameters.yaml``, the joint efforts and velocity limits of UR's ``joint_limits.yaml``, and a fixed joint
  from the world to the base.
* Changed :data:`~isaaclab_assets.robots.universal_robots.UR10e_CFG`,
  :data:`~isaaclab_assets.robots.allegro.ALLEGRO_HAND_CFG`, :data:`~isaaclab_assets.robots.fourier.GR1T2_CFG`,
  :data:`~isaaclab_assets.robots.kinova.KINOVA_GEN3_N7_CFG`,
  :data:`~isaaclab_assets.robots.ridgeback_franka.RIDGEBACK_FRANKA_PANDA_CFG` and
  :data:`~isaaclab_assets.robots.spot.SPOT_CFG` to follow their makers' published models: the UR10e link inertials, the
  Allegro finger masses, the GR1T2 foot and wrist inertials, and the joint limits of the Gen3, the Ridgeback's Panda
  and Spot.
* Changed :data:`~isaaclab_assets.robots.openarm.OPENARM_UNI_CFG` and its high-PD variant to load Enactic's unimanual
  OpenArm V1 model. The hand and tool-center-point joints are fixed as Enactic fixes them, so the arm has 9 joints. The
  ``openarm_ee_tcp`` body is an option of the ``Frame`` variant (``none`` by default, ``ee_tcp``), which
  :data:`~isaaclab_assets.robots.openarm.OPENARM_UNI_TCP_CFG` selects. Policies trained on the previous asset need
  retraining, or the sign of joint 7 changed in their inputs and actions, because joint 7 turns the other way.
* Changed :data:`~isaaclab_assets.robots.openarm.OPENARM_BI_CFG` and its high-PD variant to load Enactic's bimanual
  OpenArm V1 model. The hand and tool-center-point joints are fixed as Enactic fixes them, so the arm has 18 joints. The
  link masses, inertias and joint armature follow Enactic's values. The body is split into ``openarm_body_link0``,
  ``openarm_left_link0`` and ``openarm_right_link0``. Policies trained on the previous asset need retraining because the
  joint order changed.
* Switched the Ant and Kinova Jaco2 N7 and N6 configurations to Isaac Sim's ``Robots_Multiphysics`` assets.
* Switched Digit to the multiphysics asset and de-instanced it at spawn so the
  camera-mount collider override applies.
* Switched Humanoid to the multiphysics asset, retaining the actuator armature
  configured by Isaac Lab.
* Switched Unitree A1, Unitree Go1, and legacy Franka Panda configurations to the multiphysics assets.
* Updated the Menagerie Franka Panda configuration to load the consolidated arm and hand with the original spawn and
  actuator settings.
* **Breaking:** Changed the Franka Panda configurations to weld the separate Panda hand asset to
  ``panda_link7`` at spawn time. Updated the hand body path to ``Robot/Gripper/panda_hand``, with
  both finger bodies below it. The hand and finger masses, centers of mass and inertias are Franka's published values.
* Changed ``G1_LEGACY_CFG`` and ``G1_LEGACY_MINIMAL_CFG`` to load one G1 (37 DOF) asset built on Isaac Sim's
  multiphysics G1 model: ``G1_LEGACY_MINIMAL_CFG`` selects its ``minimal`` collision option instead of loading a
  separate copy. The asset now authors Unitree's joint armature (0.01), which the configurations' actuators override.
* Changed :data:`~isaaclab_assets.robots.unitree.G1_CFG`, :data:`~isaaclab_assets.robots.unitree.G1_MINIMAL_CFG` and
  :data:`~isaaclab_assets.robots.unitree.G1_HIGH_PD_CFG` to load one G1 (29 DOF) body built on Isaac Sim's
  multiphysics G1 model. :data:`~isaaclab_assets.robots.unitree.G1_HIGH_PD_CFG` welds the Unitree Dex3 hands onto it
  at spawn time under ``Hand_left`` and ``Hand_right``, listed in the new
  :data:`~isaaclab_assets.robots.unitree.G1_DEX3_HANDS`. The body offers ``full``, ``simplified`` and ``minimal``
  collision options and a ``Foot`` choice between Unitree's contact points and Lab's sole plate. The Dex3 thumb limits
  and left palm inertia now follow Unitree's URDF.
* Changed :data:`~isaaclab_assets.robots.anymal.ANYMAL_D_CFG` and :data:`~isaaclab_assets.robots.unitree.UNITREE_GO2_CFG`
  to load roots whose collider variant set is named ``Collision`` (was ``Colliders``), as on the other consolidated
  assets. The options (``full``, ``minimal``) and the default (``full``) are unchanged.
* Changed :data:`~isaaclab_assets.robots.unitree.H1_CFG` and :data:`~isaaclab_assets.robots.unitree.H1_MINIMAL_CFG`
  to load one H1 asset built on the Isaac Sim multiphysics H1 instead of two separate files. The ``Collision``
  variant defaults to ``full``, and ``H1_MINIMAL_CFG`` selects ``minimal``. The H1 now follows Unitree's published
  model: the hip pitch joints range from -3.14 to 2.53 rad (was +-1.57 rad), the link masses, centers of mass and
  inertias are those of Unitree's corrected URDF, and the joints carry Unitree's velocity limits.
  ``H1_CFG`` collides with Unitree's 23 primitive shapes instead of convex hulls of the visual meshes;
  ``H1_MINIMAL_CFG`` keeps its ankle and torso colliders.
* Changed the MicroDuck configurations in :mod:`isaaclab_assets.robots.microduck` to load one MicroDuck asset and
  select its ``Collision`` (``minimal`` / ``full``) and ``Drivetrain`` (``direct`` / ``backlash``) variants
  instead of loading one of four per-combination copies.
* **Breaking:** Tasks select their ``Physics`` variant, and most robot configurations use the USD default. The
  ``Robots_Multiphysics`` files default to ``physx``. :data:`~isaaclab_assets.robots.franka.FRANKA_ROBOTIQ_GRIPPER_CFG`
  on its own now loads the arm's default ``physx`` option; its tasks select ``physics``.
