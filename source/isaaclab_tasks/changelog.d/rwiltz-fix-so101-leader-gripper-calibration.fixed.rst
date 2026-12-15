* Fixed the SO-101 leader-arm task ``IsaacContrib-Stack-Cube-SO101-Joint-Teleop-v0`` keeping the follower's gripper
  closed for half of the leader's travel and never opening it fully. The leader is now calibrated with its gripper
  fully closed, and the task maps that zero onto the follower's -10 deg closed stop. Recalibrate a leader whose
  calibration was taken with the gripper at mid travel.
