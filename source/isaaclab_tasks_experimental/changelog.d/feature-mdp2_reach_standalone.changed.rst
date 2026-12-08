* Changed the MDP2 Reach tasks to define their scene, physics, and RSL-RL agent configurations instead of importing
  them from MDP1's Reach tasks.
* Changed the MDP2 Reach tasks to play with 16 environments.
* Changed the MDP2 Reach tasks to disable the robots' collisions and shrink MJWarp's constraint buffers, and the
  Franka to the gripper-only colliders of :data:`~isaaclab_assets.FRANKA_MINIMAL_CFG`.
* Changed the MDP2 Reach RSL-RL agents to train in 300 iterations of four learning epochs, which converge in under
  a minute.
