* Fixed :func:`~isaaclab.utils.math.quat_box_plus` enlarging rotations smaller than ``eps``,
  :func:`~isaaclab.utils.math.apply_delta_pose` dropping rotations at or below ``eps``, and
  :func:`~isaaclab.utils.math.quat_mul` losing small components to cancellation near the identity.
* Fixed non-finite gradients of :func:`~isaaclab.utils.math.axis_angle_from_quat` at the identity rotation and of
  :class:`~isaaclab.utils.interpolation.LinearInterpolation` for queries outside the sampled range.
* Fixed :class:`~isaaclab.utils.interpolation.LinearInterpolation` rejecting non-contiguous sample tensors.
* Fixed :func:`~isaaclab.utils.math.sample_gaussian` rejecting integer mean or standard deviation.
* Fixed :func:`~isaaclab.utils.math.create_rotation_matrix_from_view` raising a dtype mismatch for ``float64`` inputs.
* Fixed :func:`~isaaclab.utils.math.interpolate_poses` never perturbing the last intermediate position.
