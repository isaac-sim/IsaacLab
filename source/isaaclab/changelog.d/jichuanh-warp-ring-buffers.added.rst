* Added :class:`~isaaclab.utils.buffers.CircularBufferWarp` and :class:`~isaaclab.utils.buffers.DelayBufferWarp`,
  Warp counterparts of :class:`~isaaclab.utils.buffers.CircularBuffer` and
  :class:`~isaaclab.utils.buffers.DelayBuffer` whose operations, lag draws and resets included, a CUDA graph can
  capture from the first call. They allocate their storage at construction from the sample's shape and type, and
  select the batches to reset by a boolean mask.
