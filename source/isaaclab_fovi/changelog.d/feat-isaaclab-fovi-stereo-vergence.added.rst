* Added an eyeball that marks a foveated camera in the Newton viewer, turned with its gaze, as the camera's debug
  visualization: ``debug_vis=True``, :meth:`~isaaclab_fovi.sensors.FoveatedCamera.set_debug_vis` or a checkbox in the
  camera's viewer controls switch it, and :attr:`~isaaclab_fovi.sensors.FoveatedCamera.shows_eyeball` reports it.
  The eyeball is ``IsaacLab/Foveated/active_camera_eyeball.usda`` on the Nucleus server; while it is not available,
  :attr:`~isaaclab_fovi.sensors.FoveatedCamera.eyeball_available` is False and the visualization stays off.
