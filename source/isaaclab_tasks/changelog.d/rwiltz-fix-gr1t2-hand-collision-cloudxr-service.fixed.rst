* Fixed the GR1T2 pick-and-place hands and arms passing through each other on the OVPhysX and Newton backends.
  The task switched articulation self-collision off for the whole robot to keep contacts inside a hand from pushing
  the compliant hand drives off their commands. Self-collision now stays on, and only contacts between the links of
  one hand are filtered.
