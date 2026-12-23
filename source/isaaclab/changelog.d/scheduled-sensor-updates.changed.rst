* **Breaking:** Changed scene updates to capture due sensors even when unread and batch compatible cameras by
  renderer. Set ``update_period`` to the desired sampling interval or use ``CameraCfg.render_on_demand=True``
  for occasional reads.
