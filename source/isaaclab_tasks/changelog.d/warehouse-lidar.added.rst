* Added ``IsaacContrib-Navigation-Lidar``, a warehouse task in which a scripted controller or
  RSL-RL PPO agent steered a mobile base using only its latest 360-degree OvRTX lidar scan.
  The task rewarded clean arrivals and penalized low forward progress. The default PPO actor
  bounded its mean speed to prevent stalls, while ``--agent legacy`` supported older checkpoints.
