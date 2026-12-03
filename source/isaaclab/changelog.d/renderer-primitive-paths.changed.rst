* **Breaking:** Changed ``BaseRenderer.create_render_data(spec)`` to return a stable, absolute data path.
  Custom renderers should keep resources keyed by this path. Camera continued to forward legacy handles with a
  migration warning. Legacy handles and ``cleanup(None)`` were deprecated for removal in a subsequent major release.
  Call ``cleanup(path)`` only after a capture has been registered.
