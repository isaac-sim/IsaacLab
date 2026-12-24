* **Breaking:** Removed ``use_fabric`` from replay metadata. Readers should omit this field when comparing
  simulation settings.
* **Breaking:** Removed the ``kit_sources`` argument of ``reject_ovxr_runtime_conflicts`` and the Kit camera setup in the
  teleoperation entrypoints.
* **Breaking:** When preparing OVXR manually, pass the context explicitly with
  ``gym.make(task, cfg=cfg, sim=session.simulation_context)``. Prepare the session with the same ``cfg.sim``.
  OVXR no longer changes process-wide terminal mode.
