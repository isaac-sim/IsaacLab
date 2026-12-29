* Added :meth:`~isaaclab_experimental.envs.MDP2Env.capture`, :meth:`~isaaclab_experimental.envs.MDP2Env.record_step`,
  :meth:`~isaaclab_experimental.envs.MDP2Env.advance`, and :attr:`~isaaclab_experimental.envs.MDP2Env.steps_recordable`,
  so that a learner can record control steps in a CUDA graph of its own, such as its whole rollout with the policy's
  forward, and replay it without host work per step.
