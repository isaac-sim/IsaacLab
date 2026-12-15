* **Breaking:** Consolidated camera submission into ``OvxrRenderer.render(*paths)``.
  Call ``render(path)`` for one camera and replace ``render_batch(paths)`` with ``render(*paths)`` for a collection.
