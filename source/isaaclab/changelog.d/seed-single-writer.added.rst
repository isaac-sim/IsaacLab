* Added :func:`~isaaclab.utils.seed.preserve_torch_determinism` to restore the PyTorch determinism settings when a
  run inside the caller's process returns.
* Added ``isaaclab.utils.module.preserve_attribute``, moved from ``isaaclab_rl.entrypoints.common``, which still
  exports it, so core utilities can restore scoped attributes.
