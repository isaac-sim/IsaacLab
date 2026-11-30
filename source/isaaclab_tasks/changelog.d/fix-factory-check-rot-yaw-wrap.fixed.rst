* Fixed the Factory nut-thread rotation success check to request Euler angles in ``[0, 2*pi)``, which
  ``factory_utils.wrap_yaw`` expects. With the signed default range, yaws between 180 and 235 degrees were counted as
  rotated.
