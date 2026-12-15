* **Breaking:** Consolidated camera submission into ``NewtonWarpRenderer.render(*paths)``.
  Call ``render(path)`` for one camera and replace ``render_batch(paths)`` with ``render(*paths)`` for a collection.
