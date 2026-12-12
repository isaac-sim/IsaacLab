* Added :attr:`~isaaclab_fovi.sensors.FoveatedCamera.holds_gaze`: each pose update of a camera that holds its gaze
  re-aims the stored gaze at the world line of sight of its last gaze write, so a turning mount does not carry the gaze
  with it. Hybrid gaze sets it on Newton and OVRTX cameras.
