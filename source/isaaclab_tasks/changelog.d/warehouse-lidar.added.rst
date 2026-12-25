* Added ``IsaacContrib-Navigation-Lidar``, a warehouse task in which a scripted controller or
  RSL-RL PPO agent drove NVIDIA Nova Carter using only its latest 360-degree lidar scan
  from directly above the drive axle.
  OvPhysX simulated wheel motion and obstacle contacts, while OvRTX scanned instanced SimReady
  racks, cartons and concrete barriers. The task rewarded progress and clean arrivals
  before the 30-second timeout. Lidar-based costs encouraged early braking, steering
  into passable openings and pivoting out of avoidable stalls. A training curriculum
  phased out practice starts near the final rack while playback retained the full course.
  Carter used separate checkpoint directories because policies trained on the kinematic base
  needed retraining.
