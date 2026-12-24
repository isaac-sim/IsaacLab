* **Breaking:** Made the total-force and aggregate-friction properties of
  :class:`~isaaclab.sensors.BaseContactSensorData` abstract. Custom contact sensor backends must implement
  ``net_forces_w``, ``net_forces_w_history``, ``force_matrix_w``, ``force_matrix_w_history`` and ``friction_forces_w``.
