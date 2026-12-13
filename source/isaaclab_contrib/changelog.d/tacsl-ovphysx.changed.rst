* Changed :class:`~isaaclab_contrib.sensors.tacsl_sensor.VisuoTactileSensor` to read body states and signed distance
  fields through OVPhysX, so it runs without Isaac Sim. The sensor raises on other physics backends.
  Partial resets refresh contacts and tactile images only for the selected environments.
  Loading the sensor background uses Pillow. Saving visualizations (``--save_viz``) requires OpenCV.
