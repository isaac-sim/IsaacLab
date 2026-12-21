* Bumped the RSL-RL dependency to a source pin of ``rsl-rl-lib`` that merges RSL-RL ``main`` into the 6.1 extras:
  graph-captured PPO updates, observations recorded before stepping the environment, advantages normalized across
  learner ranks, and episode extras averaged with one device sync.
* Changed RSL-RL PPO and distillation training to take the observation buffers of MDP2 environments without copying
  them, since these algorithms now copy what they keep.
