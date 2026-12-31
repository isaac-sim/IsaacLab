* Fixed :func:`~isaaclab_contrib.sensors.tacsl_sensor.visuotactile_render.compute_penetration_depth` clipping depths
  before scaling them, so depths beyond the display range now saturate at 1.0.
