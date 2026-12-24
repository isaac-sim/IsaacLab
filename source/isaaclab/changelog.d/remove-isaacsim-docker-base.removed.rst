* **Breaking:** Removed the Isaac Sim-based ``base`` Docker profile with ``docker/Dockerfile.base`` and
  ``docker/.env.base``. Use the ``kitless`` profile, which is now the default of ``docker/container.py`` and
  ``docker/cluster/cluster_interface.sh``.
* **Breaking:** Removed ``isaaclab.cli.prebundles`` and ``isaaclab.cli.utils.extract_isaacsim_path``, which only
  served Isaac Sim installations. No replacement is needed.
