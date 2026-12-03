* Fixed the AutoMate assembly and disassembly ``curr_yaw`` attribute to request Euler angles in ``[0, 2*pi)``, which
  its yaw joint-limit mapping expects. With the signed default range, yaws between 180 and 235 degrees were mapped to
  negative values.
