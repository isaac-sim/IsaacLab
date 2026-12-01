* Deprecated :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.async_rendering`, which has no effect now that OVRTX
  renders synchronously through OvStage; setting it to ``True`` emits a :class:`FutureWarning`.
* Deprecated :meth:`~isaaclab_ov.renderers.OVRTXRenderer.drain_pending_renders`, which does nothing now that every
  capture completes before it is read, and :attr:`~isaaclab_ov.renderers.OVRTXBackendCfg.use_ovstage`, which has no
  effect.
* Deprecated :func:`~isaaclab_ov.cloner.ovrtx_replicate` in favor of :func:`~isaaclab_ov.cloner.ovstage_replicate`.
