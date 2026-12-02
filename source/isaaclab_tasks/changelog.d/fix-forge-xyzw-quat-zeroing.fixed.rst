* Fixed ``ForgeEnv._compute_intermediate_values`` zeroing ``noisy_fingertip_quat[:, ::3]`` (``x`` and ``w`` in XYZW
  format) instead of ``[:, 2:4]`` (``z`` and ``w``), which dropped yaw orientation information for the downward-facing
  end-effector after the WXYZ-to-XYZW migration.
