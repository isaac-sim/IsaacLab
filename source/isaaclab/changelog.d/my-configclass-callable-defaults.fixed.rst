* Fixed :func:`~isaaclab.utils.configclass` failing at class definition when a member defaults to a callable without
  a signature, such as ``torch.sin``, ``int`` or a USD schema class like ``UsdPhysics.RigidBodyAPI``. These defaults
  now become fields, like function defaults.
