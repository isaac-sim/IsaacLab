* **Breaking:** Removed the Isaac Sim-based Docker image. ``docker/Dockerfile.base`` and the ``base`` profile now
  provide the image formerly named ``kitless``. Replace the ``kitless`` profile with ``base``, and rebuild the image.
* **Breaking:** Removed ``isaaclab.cli.prebundles`` and ``isaaclab.cli.utils.extract_isaacsim_path``, which only
  served Isaac Sim installations. Use ``sys.executable`` in place of ``extract_python_exe()``.
