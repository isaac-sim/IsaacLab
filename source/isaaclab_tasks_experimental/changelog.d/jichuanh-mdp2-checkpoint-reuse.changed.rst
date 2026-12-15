* Changed the ``Isaac-Lift-Franka-MDP2``, ``Isaac-Lift-KukaAllegro-MDP2``, ``Isaac-Reach-Franka-MDP2`` and
  ``Isaac-Reach-UR10-MDP2`` registrations to name themselves in ``pretrained_checkpoint_task``, so they keep their own
  published checkpoints: those of the tasks they migrate do not fit their observations or robot settings.
