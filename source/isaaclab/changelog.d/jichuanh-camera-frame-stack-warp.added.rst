* Added :class:`~isaaclab.utils.buffers.CameraCircularBufferWarp`, a
  :class:`~isaaclab.utils.buffers.CircularBufferWarp` that appends a camera's RGB view of its RGBA buffer, channels
  first, without a copy.
* Added :class:`~isaaclab.utils.warp.WarpGraphCache`, moved from ``isaaclab_experimental.deprecated.utils``. A stage
  whose Warp array arguments moved since its capture runs eagerly instead of replaying, and a stage called inside a
  capture runs into the caller's graph.
* Added the ``out`` argument to the call of :class:`~isaaclab.utils.images.CameraFrameStack` and to the
  :class:`~isaaclab.envs.mdp.image_depth`, :class:`~isaaclab.envs.mdp.image_normals` and
  :class:`~isaaclab.envs.mdp.image_segmentation` terms, into which the observation is written.
