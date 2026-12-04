* Fixed :class:`~isaaclab.utils.buffers.CircularBuffer` silently broadcasting appended frames whose shape differs
  from the first append, and reads with keys that are not one integer index per batch.
* Fixed :meth:`~isaaclab.utils.buffers.DelayBuffer.set_time_lag` broadcasting a lag tensor that does not have one
  entry per selected batch.
* Fixed :func:`~isaaclab.utils.array.index_fill_` broadcasting Boolean masks that do not match the selected
  dimension and truncating floating-point or complex indices.
* Fixed :func:`~isaaclab.utils.array.convert_to_torch` losing precision when converting Python sequences to an
  explicit integer or double-precision dtype.
* Fixed :func:`~isaaclab.utils.images.normalize_depth` accepting ``max_depth`` or ``tanh_scale`` values that are
  not positive and finite.
* Fixed :class:`~isaaclab.utils.noise.NoiseModelWithAdditiveBias` failing on component-valued bias parameters when
  reset before its first observation.
* Fixed :class:`~isaaclab.utils.tensor_processors.DigitalFilter` with an empty feedback coefficient list ``A``
  (FIR filters), and rejected an empty input coefficient list ``B``.
* Fixed :func:`~isaaclab.utils.tensor_processors.clip` failing when both bounds are None.
