* **Breaking:** Removed the unused ``--disable_fabric`` option from play and simple agents. Omit the flag when
  launching them.
* **Breaking:** Removed support for ``--kit_args`` in the entrypoint dispatcher. Omit this option when launching tasks.
* **Breaking:** Removed :func:`~isaaclab_rl.entrypoints.common.enable_cameras_for_video`. Camera rendering no longer needs a
  launcher flag.
