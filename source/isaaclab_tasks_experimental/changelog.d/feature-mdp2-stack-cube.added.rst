* Added ``Isaac-Stack-Cube-Franka-MDP2``, the Franka stacking three cubes, trained with PPO from a sparse reward and
  start states that the task's own generators sample for each stage of the stack, drawn by their recent success.
* Added ``Isaac-Stack-Cube-Franka-Camera-MDP2``, the Franka stack with a CNN policy on fixed and wrist RGB images and a
  critic on the full state, and an RSL-RL distillation agent that learns from a trained state policy.
