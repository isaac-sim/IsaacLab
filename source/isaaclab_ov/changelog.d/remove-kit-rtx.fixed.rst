* Fixed OvPhysX native cloning failing on render-only per-environment assets, such as a visual room, with
  ``Nothing to replicate``. Native cloning now skips sources without physics; renderers clone their own scene.
