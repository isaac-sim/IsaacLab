* **Breaking:** Consolidated camera submission into ``BaseRenderer.render(*paths)``.
  Call ``render(path)`` for one camera and replace ``render_batch(paths)`` with ``render(*paths)`` for a collection.
  Pass the path positionally if a caller previously used ``render(render_data=path)``.
  Custom renderers must implement ``render(self, *render_data: str)`` to accept any number of paths.
