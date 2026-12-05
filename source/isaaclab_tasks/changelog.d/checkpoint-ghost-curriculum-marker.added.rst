* Marked the Franka Pour and UR10 single-push curriculum terms as unsupported by ghosts (``supports_ghosts = False``), which
  disable curriculum terms, so ``--checkpoint_ghosts`` rejects those tasks at launch instead of breaking their resets.
