* Changed ``--checkpoint pretrained`` on an MDP2 task, ``<task>-MDP2``, to fall back to the published checkpoint of
  ``<task>``, the task it migrates, when none is published under the MDP2 task's name. A registration's
  ``pretrained_checkpoint_task`` keyword names the only task looked up.
