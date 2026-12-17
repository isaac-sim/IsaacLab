* **Breaking:** Removed ``IsaacContrib-Franka-Pour`` and its manager-based implementation.
  Use ``Isaac-Pour-Franka-MDP2`` from ``isaaclab_tasks_experimental`` and set
  ``env.task.events.reset.params.source.path`` to select a local reset dataset.
