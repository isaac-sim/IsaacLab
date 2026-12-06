* Changed :data:`~isaaclab_experimental.mdp2.mdp.image_rgb` to observe a camera's RGB image channel first as
  ``float32``, scaled to [0, 1] and normalized by a ``mean`` and ``std`` per channel, as convolutional policies take
  it, instead of the ``uint8`` image as it is.
