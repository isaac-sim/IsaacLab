* **Breaking:** Removed ``IsaacContrib-Franka-Pour`` and its manager-based implementation.
  Use ``Isaac-Pour-Franka-MDP2`` from ``isaaclab_tasks_experimental`` and load a file saved by
  ``scripts/tools/generate_reset_states.py`` with ``mdp.FromFile``.
