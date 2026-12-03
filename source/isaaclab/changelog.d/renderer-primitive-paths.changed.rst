* **Breaking:** Changed ``BaseRenderer.create_render_data(spec)`` to return a stable, absolute data path.
  Custom renderers choose how to resolve that path. Camera continued to forward legacy handles with a
  migration warning. Legacy handles and ``cleanup(None)`` were deprecated for removal in a subsequent major release.
  Call ``cleanup(path)`` only after a capture has been registered.
