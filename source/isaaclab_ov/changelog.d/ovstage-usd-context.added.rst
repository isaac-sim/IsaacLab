* Added :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.usd_context` and
  :attr:`~isaaclab_ov.stage.OvstageBackendCfg.usd_context`, which create the OVStage that an OVRTX renderer's scene is
  populated into through an Isaac Sim USD context that Isaac Lab owns. An application such as a viewer attaches its own
  context to the stage with ``attach(usd_context.stage_id)`` and reads it through its panes.
* Added :meth:`~isaaclab_ov.renderers.OVRTXRenderer.request_pick` and
  :meth:`~isaaclab_ov.renderers.OVRTXRenderer.set_selection_outline`: viewport picking of a camera's next render and a
  selection outline in every render product.
* Added :meth:`~isaaclab_ov.renderers.OVRTXRenderer.set_idle`, which leaves a camera that nobody reads out of the
  renderer's steps until a step reads it again.
* Changed :class:`~isaaclab_ov.renderers.OVRTXRenderer` to write only the visibility of a hidden visualization marker
  group, skipping its per-frame pose writes, and to author a group's marker instances in one USD change block.
