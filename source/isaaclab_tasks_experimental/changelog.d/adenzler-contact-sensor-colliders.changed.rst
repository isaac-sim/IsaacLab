* Changed the contact sensors of the MDP2 velocity tasks (ANYmal-B/C/D, A1, Cassie, G1 and H1) to sense only the robot
  bodies with colliders, through the new ``contact_forces_on`` helper. The other bodies never reported a contact.
* Removed ANYmal-D's ``undesired_contacts`` reward: its minimal colliders leave the thighs without colliders, so the
  reward was always zero.
