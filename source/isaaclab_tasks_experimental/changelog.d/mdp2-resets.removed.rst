* **Breaking:** Removed the task-local ``reset_bank.py`` of ``Isaac-Lift-KukaAllegro-MDP2``, its ``reset_from_bank``
  term, and its ``bank_size``, ``history_length``, ``target_success_rate`` and ``kappa`` parameters. Use
  :func:`~isaaclab_experimental.mdp2.mdp.reset_to_states` with ``source=FromTask(..., num_states=...)`` and a
  :class:`~isaaclab.envs.reset.ResetStateSamplerCfg` with a
  :class:`~isaaclab.envs.reset.BetaSamplingScoreCfg`, and read the reset states with
  :func:`~isaaclab_experimental.mdp2.mdp.get_reset_states`.
