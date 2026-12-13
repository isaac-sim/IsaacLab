* Changed the humanoid AMP ``MotionLoader`` to return body rotations in ``(x, y, z, w)`` order, converting the
  motion file's ``(w, x, y, z)`` rotations once at load.
* Replaced hand-written quaternion SLERP in the humanoid AMP motion loader, the Rizon coffee scripted policy, and the
  G1 Newton wrist-target ramp with :func:`~isaaclab.utils.math.quat_slerp`.
