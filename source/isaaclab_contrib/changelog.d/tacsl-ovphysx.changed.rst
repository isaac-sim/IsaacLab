* Changed :class:`~isaaclab_contrib.sensors.tacsl_sensor.VisuoTactileSensor` to read body states and signed distance
  fields through OVPhysX, so it runs without Isaac Sim. The sensor raises on other physics backends.
  Partial resets refresh contacts and tactile images only for the selected environments.
  The default sampling path avoids a GPU mask readback. The camera clock advances between tactile samples.
  Loading the sensor background uses Pillow. Saving visualizations (``--save_viz``) requires OpenCV.
  The normal channel follows the outward pad axis. On the GelSight R15 this corrects a swap between
  normal and shear forces. Compression along the inward direction is negative.
