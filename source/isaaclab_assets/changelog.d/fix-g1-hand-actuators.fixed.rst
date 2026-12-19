* Fixed NaN in ``Isaac-Velocity-Rough-G1`` under MuJoCo Warp by raising the G1 hand joint armature from
  0.001 to 0.02. MuJoCo Warp drops the implicit damping of saturated actuators, which made the light hand
  joints unstable under the arm group's damping.
