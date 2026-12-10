* Changed DC motor and neural actuator configs to author ``NewtonEffortSpeedClampingAPI`` instead of
  ``NewtonDCMotorClampingAPI``, which ``newton-usd-schemas`` 0.9 deprecates. A kept asset actuator prim
  with the deprecated schema now gets the replacement with its values unchanged.
* Changed the minimum ``newton-usd-schemas`` version to 0.9.0, which Newton 1.9 requires for its
  actuator schemas.
