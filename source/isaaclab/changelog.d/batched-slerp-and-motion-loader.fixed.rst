* Fixed :func:`~isaaclab.utils.math.interpolate_rotations` discarding the start rotation ``R1`` when the rotation
  angle is below ``0.05`` radians with ``axis_angle=True``.
* Fixed :func:`~isaaclab.utils.datasets.resample_motion` leaving non-unit root quaternions unnormalized during SLERP
  resampling, and fixed :class:`~isaaclab.utils.datasets.MotionLibrary` rejecting 1-element NPZ ``fps`` arrays under
  NumPy 2 or floating-point equivalent ``target_fps`` values.
