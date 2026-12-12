* Fixed hybrid gaze in :class:`~isaaclab_fovi.mdp.GazeAction` and :class:`~isaaclab_fovi.mdp.BinocularGazeAction`
  letting the fixation drift while the head catches up. The eyes were aimed once per step from the head's pose at its
  start, and the head kept turning through the step's physics, so on Newton and OVRTX images the line of sight trailed
  the target by a step of head motion, about 1.5 degrees on a Galbot G1 neck. Each eye now holds its line of sight
  through the head's turn.
