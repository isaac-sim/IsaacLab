* Added a warning when a contact sensor senses rigid bodies without an enabled collider. These bodies can never report a
  contact, yet the sensor updates their buffers every step.
