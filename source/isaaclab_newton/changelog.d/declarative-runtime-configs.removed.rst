* **Breaking:** Removed ``ContactSensorCfg.from_base_cfg()`` and ``sensor_body_prim_expr``. Pass the core
  ``ContactSensorCfg`` directly and use ``prim_path``. Newton now reports unsupported options when creating the sensor.
