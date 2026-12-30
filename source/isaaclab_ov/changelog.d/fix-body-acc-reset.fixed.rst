* Rigid objects and collections now report the latest OVPhysX solver acceleration. Direct velocity writes no longer
  cause a spike. To include prescribed velocity changes or average over multiple steps, difference the velocities
  at the two endpoints and divide by the elapsed time.
