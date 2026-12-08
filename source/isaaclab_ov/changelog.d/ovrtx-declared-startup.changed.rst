* Move OVRTX startup-mode selection to launch configuration resolution and native resource acquisition to
  :class:`~isaaclab_ov.renderers.OVRTXRenderer`. Clone preparation only determines scene ownership.
* **Breaking change:** Reject late cameras that require modes disabled at startup instead of silently changing
  their rendering mode. Declare all cameras in the configuration passed to
  :func:`~isaaclab.app.launch_simulation`. Compatible late cameras remain supported.
