* Changed :func:`~isaaclab.utils.leapp.joint_names_resolver` to read only the public ``joint_names`` of the data
  object. LEAPP write interception passes the selected joint names instead of private ``_joint_names`` and
  ``_joint_ids`` attributes. Data objects whose joint tensors LEAPP labels must expose ``joint_names``.
