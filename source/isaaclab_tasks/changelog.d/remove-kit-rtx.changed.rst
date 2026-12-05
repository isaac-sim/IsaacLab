* Changed the ``rtx`` renderer preset to always select :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`. It
  selected the Isaac RTX renderer when Kit was running.
* Changed the G1 locomanipulation XR head panels to stop isolating the camera from SceneUI, since that required the
  removed Isaac RTX camera renderer.
