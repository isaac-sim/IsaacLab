* Added environment training progress to RSL-RL training checkpoints: for an environment with ``checkpoint`` and
  ``restore`` methods, such as :class:`~isaaclab_experimental.envs.MDP2RLEnv`, the runner saves its progress, such as
  its curricula's, with each checkpoint and restores it when training resumes.
