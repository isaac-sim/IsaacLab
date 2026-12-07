* Changed :class:`~isaaclab.utils.images.CameraFrameStack` to keep its frames in a
  :class:`~isaaclab.utils.buffers.CameraCircularBufferWarp` and replay each append and read as a CUDA graph; LEAPP
  export stacks them in a :class:`~isaaclab.utils.buffers.CircularBuffer` as before.
