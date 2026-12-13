* Changed :class:`~isaaclab_contrib.sensors.tacsl_sensor.VisuoTactileSensor` to read body states and signed distance
  fields through OVPhysX, so it runs without Isaac Sim. The sensor raises on other physics backends. The tactile
  sensor example now runs on OVPhysX with an OVRTX camera, and twists the contact object with 1e-4 N·m instead of
  10 N·m, which threw the nut off the pad and left the tactile outputs at zero.
