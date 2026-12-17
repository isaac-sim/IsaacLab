* **Breaking:** Removed the unused ``--disable_fabric`` option from play and simple agents. Omit the flag when
  launching them.
* **Breaking:** Removed the fusing of option-like ``--kit_args`` values in the entrypoint dispatcher and the RmpFlow branch of
  the zero agent.
* **Breaking:** Removed :func:`~isaaclab_rl.entrypoints.common.enable_cameras_for_video`. Camera rendering no longer needs a
  launcher flag.
