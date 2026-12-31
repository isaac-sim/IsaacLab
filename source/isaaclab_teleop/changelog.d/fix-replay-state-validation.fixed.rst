* Fixed ``replay_demos --validate_states`` skipping cable, deformable, rigid object collection, and
  surface gripper states. Replay reports missing asset groups and continues checking the rest of the scene.
  A partial state recording now raises an error at the first action with missing data.
