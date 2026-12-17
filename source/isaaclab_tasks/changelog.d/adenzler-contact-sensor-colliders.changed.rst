* **Breaking:** Changed the contact sensors of the velocity tasks (ANYmal-B/C/D, A1, Asimov-1, Cassie, Digit, G1, Go2,
  H1, H2, MicroDuck and Spot) and of the G1 and MicroDuck motion-tracking tasks to sense only the robot bodies with
  colliders. The other bodies never reported a contact. Terms that read sensor bodies by name are unchanged; code that
  indexes these sensors' buffers by position must look the bodies up by name with
  :meth:`~isaaclab.sensors.ContactSensor.find_sensors`. The G1 motion-tracking self-collision force matrix also drops
  the filter columns of the bodies without colliders, which were always zero.
* **Breaking:** Removed ANYmal-D's ``undesired_contacts`` reward, and with it the ``Episode_Reward/undesired_contacts``
  log entry, and Digit's rods from its ``undesired_contacts`` reward, which keeps penalizing the tarsus. The minimal
  colliders of ANYmal-D leave its thighs without colliders, and Digit's rods have none, so these terms were always
  zero.
