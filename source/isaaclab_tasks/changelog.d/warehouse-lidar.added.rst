* Added ``IsaacContrib-Navigation-Lidar``, a warehouse task in which a scripted controller or
  RSL-RL PPO agent drove NVIDIA Nova Carter using only its latest 360-degree lidar scan
  from directly above the drive axle.
  OvPhysX simulated wheel motion and obstacle contacts, while OvRTX scanned instanced SimReady
  racks, cartons and concrete barriers. The task rewarded measured progress and clean arrivals.
  Carter used separate checkpoint directories because policies trained on the kinematic base
  needed retraining.
