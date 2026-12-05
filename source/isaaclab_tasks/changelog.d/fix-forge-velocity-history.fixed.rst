* Fixed FORGE policy linear and angular velocity observations to use consecutive noisy poses
  without overwriting Factory's true-pose history, and corrected the XYZW
  quaternion projection to retain yaw motion with unit rotations. Existing policy checkpoints may need retraining
  because the velocity inputs changed.
