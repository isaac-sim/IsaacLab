* **Breaking:** Changed ``BaseRenderer.create_render_data(spec)`` to return a stable, absolute data path.
  Custom renderers must resolve this path to their camera resources in subsequent calls.
  Call ``cleanup(path)`` only after a capture has been registered.
