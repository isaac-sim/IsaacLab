* Changed the ``tactile-sensor`` example to run on OVPhysX with an OVRTX camera, so it needs the ``ov`` extra instead
  of Isaac Sim. It twists the contact object with 1e-4 N·m instead of 10 N·m, which threw the nut off the pad and left
  the tactile outputs at zero.
