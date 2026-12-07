* Removed :class:`~isaaclab.physics.PhysxAutoCfg` and the ``isaacsim_physx`` physics option of
  :func:`~isaaclab.app.launch_simulation`. Isaac Sim PhysX remains the physics of a
  :class:`~isaaclab.sim.SimulationCfg` without ``physics``.
* Removed ``isaaclab.utils.backend_utils.KIT_SELECTOR_REPLACEMENTS`` and ``warn_kit_selector`` with the last Kit
  selector.
* Removed the ``isaacsim_physx`` variant of the asset benchmark suites. Use ``physx``.
