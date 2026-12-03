* Added :attr:`~isaaclab_ov.renderers.OVRTXBackendCfg.minimal_only`, which clone preparation sets when every OVRTX
  consumer is a Minimal camera of the scene, so the native engine starts without real-time path tracing and path
  tracing and does not reserve their memory. A later simulation that needs other modes first releases the resources
  OVRTX retained.
