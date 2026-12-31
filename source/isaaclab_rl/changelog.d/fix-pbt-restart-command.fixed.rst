* Fixed population-based training with RL-Games, where a replaced policy failed to restart. The restart command was
  rebuilt from the Hydra overrides alone, so it lacked the ``train`` command, ``--rl_library`` and options such as
  ``--max_iterations``, and passed ``--num_envs=None`` when no count was given. A policy now restarts with the arguments
  of its original launch.
