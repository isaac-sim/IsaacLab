* Fixed removed Newton articulations and IMU, PVA and joint-wrench sensors, with their GPU buffers, staying alive
  after their scene dropped them: solver-output requests, native-actuator and post-step hooks, actuator controls and
  tendon controls held them, some until the simulation was cleared.
