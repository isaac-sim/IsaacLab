Changelog
=========

.. towncrier release notes start

0.2.3 (2026-12-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed the foveated cameras to take the simulation they belong to as a required constructor argument,
  ``FoveatedCamera(cfg, sim)``. The viewer eyeball draws into that simulation's viewer windows.


0.2.2 (2026-12-05)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed Isaac RTX support from :class:`~isaaclab_fovi.sensors.FoveatedCamera`. Use the ``ovrtx``,
  ``newton_warp`` or ``newton_optix`` renderer.


0.2.1 (2026-12-04)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bound foveated camera ray buffers through the Newton capture path.


0.2.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an eyeball that marks a foveated camera in the Newton viewer, turned with its gaze, as the camera's debug
  visualization: ``debug_vis=True``, :meth:`~isaaclab_fovi.sensors.FoveatedCamera.set_debug_vis` or a checkbox in the
  camera's viewer controls switch it, and :attr:`~isaaclab_fovi.sensors.FoveatedCamera.shows_eyeball` reports it.
  The eyeball is ``IsaacLab/Foveated/active_camera_eyeball.usda`` on the Nucleus server; while it is not available,
  :attr:`~isaaclab_fovi.sensors.FoveatedCamera.eyeball_available` is False and the visualization stays off.
* Added gaze and foveation controls for foveated cameras to the Newton viewer, below the Camera Source selector while
  a foveated camera is the window's source, with sliders kept in sync with the camera's gaze and a discrete,
  log-spaced ``cmf_a`` selector (:attr:`~isaaclab_fovi.sensors.ViewerGazeControls.cmf_a_values`).
* Added :meth:`~isaaclab_fovi.sensors.FoveatedCamera.set_cmf_a`, which changes the CMF constant of fixed-count
  Newton foveated cameras at runtime.
* Added binocular gaze for two foveated cameras on one body: :class:`~isaaclab_fovi.mdp.BinocularGazeActionCfg`
  moves a shared version and a vergence in software, physical or hybrid gaze, with
  :func:`~isaaclab_fovi.mdp.binocular_gaze_state` and :class:`~isaaclab_fovi.mdp.binocular_gaze_teacher_labels`.
  :func:`~isaaclab_fovi.mdp.binocular_gaze_angles` aims both eyes by a version and a vergence without an action term.
* Added :data:`~isaaclab_fovi.assets.PAN_TILT_STEREO_OFFSETS`, two eyes on the pan-tilt mount.
* Added physical, hybrid and dual (experimental) gaze to :class:`~isaaclab_fovi.mdp.GazeActionCfg` through its
  ``mode`` and :class:`~isaaclab_fovi.mdp.GazeRigCfg`: the gaze actions turn a rig's joints, the retina while the
  rig follows, or both independently.
* Added :data:`~isaaclab_fovi.assets.PAN_TILT_CFG`, a two-joint pan-tilt mount for a camera, which
  :func:`~isaaclab_fovi.assets.spawn_pan_tilt` builds in the stage.
* Added :meth:`~isaaclab_fovi.sensors.FoveatedCamera.update_mount`, which reads the camera's mount before a lazily
  updated camera renders; hybrid gaze and the tracked-mount teacher aim from it.
* Added :attr:`~isaaclab_fovi.sensors.FoveatedCamera.gaze_writes`, which counts
  :meth:`~isaaclab_fovi.sensors.FoveatedCamera.set_gaze_angles` calls, so hybrid gaze starts a new fixation after a
  gaze set from elsewhere.
* Added ``target_w`` to :class:`~isaaclab_fovi.mdp.gaze_teacher_labels`: a function of the environment that returns
  each environment's target point in the world, for a target that is not fixed to one asset, such as the object a
  command picks among several.
* Added tracked gaze mounts on Isaac RTX: :meth:`~isaaclab_fovi.sensors.FoveatedCamera.update_mount` now reads the
  mount of a camera that holds its gaze in its prim, so :class:`~isaaclab_fovi.mdp.GazeActionCfg` takes
  ``mount="tracked"``, and with it the physical, hybrid and dual gaze modes, with every renderer.
* Introduced ``isaaclab_fovi`` and the ``fovi`` installation extra, providing
  :class:`~isaaclab_fovi.sensors.FoveatedCamera`, a foveated camera sensor for the Newton (Warp and OptiX),
  Isaac RTX and OVRTX renderers whose gaze moves inside a physical camera's field of view.
* Added active-gaze manager terms in :mod:`isaaclab_fovi.mdp`: a gaze action with a fixed or tracked camera mount,
  a gaze observation, and teacher gaze labels.
* Added modal-label pooling for segmentation outputs, which keeps their native dtype (``pool_int_mode="modal"``,
  the only accepted value); ``pool_mode`` pools the other outputs and accepts only fovi's modes.

Fixed
^^^^^

* Fixed :class:`~isaaclab_fovi.mdp.gaze_teacher_labels` rendering a frame for every label, also between the frames
  a policy observes: it read the camera's position from its data, which updates the image. It now reads
  :attr:`~isaaclab_fovi.sensors.FoveatedCamera.mount_pos_w`, which
  :meth:`~isaaclab_fovi.sensors.FoveatedCamera.update_mount` refreshes.
* Fixed the gaze teacher of a tracked mount aiming from the mount of the step before: a lazily updated camera
  records its mount only when its data is read. The teacher now reads it with
  :meth:`~isaaclab_fovi.sensors.FoveatedCamera.update_mount`.
* Fixed :class:`~isaaclab_fovi.mdp.gaze_teacher_labels` raising a ``TypeError`` when its target names every body
  of the asset, as naming a rigid object's only body does, which resolves the body ids to a slice.
