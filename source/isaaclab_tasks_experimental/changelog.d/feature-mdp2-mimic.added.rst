* Added ``Isaac-BeyondMimic-G1-MDP2``, the G1 whole-body motion tracking task written with MDP2 and trained with PPO.
* Added ``Isaac-SuperMimic-G1-MDP2``, the same task trained with the model-based SuperMimic learner.
* Added the choice of the clip these tasks track, with ``env.task.events.reset_to_motion.params.motion_file``.
* Added ``Isaac-Velocity-Rough-G1-MDP2``, G1 velocity tracking on rough terrain with a height scan, and
  ``Isaac-Velocity-Rough-G1-Camera-MDP2``, which distills its policy into one that sees the terrain through a depth camera.
