* Fixed pose and velocity readings for world-jointed articulation roots and corrected root pose writes
  to account for the joint coordinates and child-side anchor. Direct root velocity writes to these
  articulations now warn and leave the joint-controlled velocity unchanged.
