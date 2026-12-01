* Added :attr:`~isaaclab_ov.renderers.OVRTXBackendCfg.minimal_only`, which starts the native engine with only RTX
  Minimal available when launch preparation finds that every OVRTX consumer is a Minimal camera.
* Added a release of OVRTX's retained graphics resources when a later simulation or OVXR session needs different
  startup render modes, after every OVRTX engine of the earlier simulation has closed.
