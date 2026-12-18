* Added a warning when a contact sensor senses rigid bodies without an enabled collider. These bodies can never report a
  contact, yet the sensor updates their buffers each time it updates.
* Added :func:`~isaaclab.sim.utils.get_body_colliders` to get the colliders a rigid body owns.
