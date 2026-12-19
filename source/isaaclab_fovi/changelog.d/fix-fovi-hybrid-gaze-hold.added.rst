* Added :attr:`~isaaclab_fovi.sensors.FoveatedCamera.holds_gaze`: each pose update of a camera that holds its gaze
  re-aims the stored gaze at the world line of sight of its last gaze write, so a turning mount does not carry the gaze
  with it. Hybrid gaze turns it on with :meth:`~isaaclab_fovi.sensors.FoveatedCamera.hold_gaze` on cameras that
  :attr:`~isaaclab_fovi.sensors.FoveatedCamera.turns_pose_by_gaze`, and its resets release the reset environments'
  hold with :meth:`~isaaclab_fovi.sensors.FoveatedCamera.release_gaze`.
