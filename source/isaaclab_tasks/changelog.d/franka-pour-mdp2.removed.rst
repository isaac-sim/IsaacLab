* **Breaking:** Removed ``IsaacContrib-Franka-Pour`` and its ``contrib.franka_pour`` package.
  Use ``IsaacContrib-Franka-Pour-MDP2`` from ``isaaclab_tasks_experimental``. Train a new checkpoint
  for playback or resume. The critic changed from 86 to 85 inputs. Use the previous release
  for old checkpoints and Python imports.
* Removed ``scripts/tools/generate_franka_pour_reset_dataset.py`` and the task-specific reset format.
  Generate fresh starts with ``scripts/tools/generate_reset_states.py``. Replace ``env.reset_dataset_path``
  with ``cfg.task.events.reset.params["source"] = mdp.FromFile("pour.pt")`` and
  ``env.pour_target_frac`` with ``cfg.task.commands.target.params["fraction"]``.
* Replaced ``env.source_fill_level`` with ``fill_bounds(level)`` on the media grid. Size
  ``max_active_cells_per_world`` for the particle count with ``max_active_cell_count=-1`` as shown in
  the `Pour README <https://github.com/isaac-sim/IsaacLab/blob/main/source/isaaclab_tasks_experimental/isaaclab_tasks_experimental/mdp2/pour/README.md#fill-and-delivery>`_.
* Removed ``ISAACLAB_FRANKA_POUR_CUPS_USD_PATH``. Set ``cfg.scene.source_cup.spawn.usd_path`` and
  ``cfg.scene.target_cup.spawn.usd_path`` to the local USD file, keeping each cup's variant.
