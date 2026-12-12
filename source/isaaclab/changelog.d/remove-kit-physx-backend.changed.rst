* Changed :class:`~isaaclab.sim.spawners.from_files.MeshFileCfg` to author mesh files loaded with ``trimesh``
  directly as a USD mesh prim instead of converting them with the Kit asset converter.
* Changed the URDF and MJCF converters to always load the standalone ``isaacsim-asset-isolated`` importers.
* Changed the default Isaac asset root to the US asset mirror instead of reading it from the Kit experience file.
* Changed a ``"cuda"`` simulation device to resolve to ``"cuda:0"``.
* Changed ``render_enabled`` of the environments to only skip post-reset re-renders of RTX sensors.
* Changed the contact sensor total and aggregate friction force properties to be implemented by every backend.
