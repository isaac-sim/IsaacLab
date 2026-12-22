* Added MDP2 differential and Pink inverse kinematics actions for interactive scenes, named joint offsets
  and signed gripper commands to reuse existing robot controls.
* Added an opt-in episode-wide lifetime for MDP2 quantities and terminations so a later subtask can track
  an object from the start of the episode without advancing its milestones early.
