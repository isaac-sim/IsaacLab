* Added binocular gaze for two foveated cameras on one body: :class:`~isaaclab_fovi.mdp.BinocularGazeActionCfg`
  moves a shared version and a vergence in software, physical or hybrid gaze, with
  :func:`~isaaclab_fovi.mdp.binocular_gaze_state` and :class:`~isaaclab_fovi.mdp.binocular_gaze_teacher_labels`.
  :func:`~isaaclab_fovi.mdp.binocular_gaze_angles` aims both eyes by a version and a vergence without an action term.
* Added :data:`~isaaclab_fovi.assets.PAN_TILT_STEREO_OFFSETS`, two eyes on the pan-tilt mount.
