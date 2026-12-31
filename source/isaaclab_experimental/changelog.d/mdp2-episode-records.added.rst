* Added ``Event.record_state`` to include per-world scalar and vector reset samples in MDP2 episode records
  without adding quantities or training metrics.
* Added public episode masks and indices to ``MDP2RLEnv`` and optional per-step recording of
  completed episodes, terminal subtask activation, scores, hold streaks and repeating events
  with or without an episode budget.
* Added ``mdp2.episode_number`` so terms can read each world's current episode number with episode streams enabled.
