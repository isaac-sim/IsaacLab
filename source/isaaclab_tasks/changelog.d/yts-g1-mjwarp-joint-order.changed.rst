* **Breaking:** Changed the G1 velocity robot (``Isaac-Velocity-Rough-G1-29DoF`` and
  ``Isaac-Velocity-Rough-G1-Depth-Student``) to the Newton MjWarp joint order on every backend. The published
  teacher checkpoint was trained on MjWarp, so on Isaac Sim PhysX and OvPhysX it previously read and wrote joints
  in a different order and the student did not learn. G1 policies trained on Isaac Sim PhysX or OvPhysX before this
  change used the native order; replay them with the Hydra override ``env.scene.robot.joint_ordering=null``.
