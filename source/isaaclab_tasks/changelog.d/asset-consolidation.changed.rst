* Changed the H2 Sharpa tabletop wrist cameras to the hands' new prim paths under ``Hand_left`` and ``Hand_right``.
* Updated the tabletop Franka task's gripper contact paths and preserved the wrist camera calibration on the official
  Robotiq 2F-85 attachment.
* Migrated Assemble-Trocar to the consolidated G1 and preserved its camera poses on the torso and wrists.
* Switched Factory, Forge, and AutoMate to the consolidated Franka with welded force sensor, Panda hand, and fingertip parts.
* Switched both NIST Franka robot configurations to the consolidated arm and welded Panda hand.
* Sample the NIST Franka robot point cloud from the Panda hand and both fingers.
* Select the NIST Franka arm and hand USD Physics variant according to the backend preset.
* Updated Franka Pour to load the consolidated Franka arm and hand and record both asset paths in the reset dataset
  contract.
* Pointed Franka Pour at a consolidated copy of the published reset states with the task contract re-stamped
  because the dataset generator currently fails on main.
* Updated Franka Panda task paths for hand and finger sensors, wrist cameras, and coupled-solver
  bodies to use the welded hand under ``Robot/Gripper``.
* Changed the G1 motion tracking, 29 DOF velocity and G1 terrain tasks to load the consolidated G1 (29 DOF) asset,
  selecting the collision and foot options that match the asset they used before.
* Changed the G1 locomanipulation contact sensors to the hand links under ``Robot/Hand_left`` and
  ``Robot/Hand_right``, where the welded Dex3 hands now spawn.
* Changed the ANYmal-D and Go2 rough-terrain velocity tasks to select the ``Collision`` variant set (was
  ``Colliders``) of their robot assets.
* Changed the stacking tasks' cubes to load one block asset, ``Props/Blocks/block.usda`` under
  :data:`~isaaclab.utils.assets.ISAACLAB_CONSOLIDATED_ASSET_DIR`, and pick each cube's colour through
  ``visual_material_bindings`` instead of loading one Isaac Sim file per colour.
* Changed the GR1T2 exhaust-pipe and nut-pour tasks and the Franka bin-stack task to load one sorting bin asset,
  ``Mimic/nut_pour_task/nut_pour_assets/sorting_bin.usda``, with the black bin's colour chosen through
  ``visual_material_bindings``; the exhaust-pipe task now loads the nut-pour task's table, which composes the same
  as its own copy.
* Changed the H2 Sharpa AGX packing and apple pick-and-place tasks to load one Lightwheel table asset,
  ``Objects/Lightwheel/Table256/Table256.usda``, and select the table cloth with its ``Accessory`` variant instead of
  loading ``Table256_cloth.usd``.
* Selected the arm's ``physics`` and the Robotiq gripper's ``Physx_Mimic`` options in the tabletop Franka task, now that
  the robot configurations leave the ``Physics`` variant to the task.
