* **Breaking:** G1 InspireFTP now runs on OVPhysX at 240 Hz with 12 physics steps per command,
  preserving the 20 Hz control rate. Update physics-step callbacks that assumed 120 Hz.
  Pink IK loads the packaged ``G1_inspire_kinematics.urdf`` for hand kinematics.
