* Deprecated ``compute_symmetric_states`` in ``isaaclab_tasks.core.cartpole.mdp.symmetry``,
  ``isaaclab_tasks.core.velocity.mdp.symmetry.anymal``, ``isaaclab_tasks.core.velocity.mdp.symmetry.g1`` and
  ``isaaclab_tasks.contrib.microduck.mdp.symmetry``. Each now applies the reflections compiled from
  ``CARTPOLE_SYMMETRY_CFG``, ``ANYMAL_SYMMETRY_CFG``, ``G1_SYMMETRY_CFG`` or ``MICRODUCK_SYMMETRY_CFG``; set that
  constant as the agent's symmetry configuration instead.
