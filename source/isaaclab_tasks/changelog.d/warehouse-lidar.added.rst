* Added ``IsaacContrib-Navigation-Lidar``, a warehouse navigation task with a scripted controller
  and a trainable RSL-RL PPO agent. Both used only the latest 360-degree OvRTX lidar scan to
  steer a mobile base around obstacles. The task rewarded clean arrivals and penalized low
  forward progress. The PPO actor bounded its mean speed to avoid stalling on negative commands
  and retained ``--agent legacy`` for checkpoints trained with an unbounded mean.
