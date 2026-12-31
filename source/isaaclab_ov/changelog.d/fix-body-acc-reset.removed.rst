* Removed ``RigidObjectCollection.reshape_data_to_view_2d``. To flatten a Warp array in body-major order,
  use ``wp.clone(data.transpose(), device=device).flatten()``.
