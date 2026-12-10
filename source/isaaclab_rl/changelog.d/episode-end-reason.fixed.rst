* Fixed the RL-Games wrapper bootstrapping episodes that terminated and timed out on the same step, and the
  Stable-Baselines3 wrapper bootstrapping time-outs of finite-horizon tasks. All wrappers now bootstrap only
  time-outs that did not terminate, and only for infinite-horizon tasks.
