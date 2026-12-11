* Added ``ovphysx`` physics presets to the MDP2 Lift and velocity tasks, with the values of their core counterparts.
* Added MDP1's logs to the MDP2 tasks: ``Metrics/success_rate`` for each task, the velocity errors of the velocity
  tasks, the pose errors of the Reach and Lift tasks, and the curricula of Reach and Lift under ``Curriculum/``.
* Added camera images to ``Isaac-Cartpole-Camera-MDP2``, which :meth:`~isaaclab_experimental.envs.MDP2RLEnv.read_images` renders.
* Added ``Isaac-Lift-SO101-MDP2``, the SO-101 arm lifting a 3 cm cube, with Newton MJWarp and OvPhysX presets.
