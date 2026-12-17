* Changed the contact sensors of the velocity tasks (ANYmal-B/C/D, A1, Asimov-1, Cassie, Digit, G1, Go2, H1, H2 and
  Spot) and of the G1 motion-tracking task to sense only the robot bodies with colliders. The other bodies never
  reported a contact. Terms that read sensor bodies by name are unchanged.
* Removed ANYmal-D's ``undesired_contacts`` reward and Digit's rods from its ``undesired_contacts`` reward. The minimal
  colliders of ANYmal-D leave its thighs without colliders, and Digit's rods have none, so these were always zero.
