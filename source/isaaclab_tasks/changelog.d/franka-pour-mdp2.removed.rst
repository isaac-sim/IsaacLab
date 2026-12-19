* **Breaking:** Removed ``IsaacContrib-Franka-Pour`` and its manager-based implementation.
  Use ``IsaacContrib-Franka-Pour-MDP2`` from ``isaaclab_tasks_experimental``.
* Removed ``scripts/tools/generate_franka_pour_reset_dataset.py`` and the task-specific reset format.
  Regenerate old files with ``scripts/tools/generate_reset_states.py``. Replace ``env.reset_dataset_path``
  with ``cfg.task.events.reset.params["source"] = mdp.FromFile("pour.pt")``. Replace ``env.source_fill_level``
  with ``cfg.scene.media.spawn.lower, cfg.scene.media.spawn.upper = fill_bounds(level)`` and
  ``env.pour_target_frac`` with ``cfg.task.commands.target.params["fraction"]``.
