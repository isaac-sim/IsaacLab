* Fixed ``--checkpoint pretrained`` with a skrl ``--algorithm`` other than the one a task's checkpoint was published
  for loading that checkpoint and failing with a ``state_dict`` mismatch. Checkpoints of a non-default algorithm,
  such as IPPO, are named with the algorithm, so playback reports that no checkpoint is published for it. The
  :func:`~isaaclab_rl.utils.pretrained_checkpoint.get_pretrained_checkpoint_algorithm` helper and the ``algorithm``
  argument of the checkpoint path helpers keep the published and fetched names in agreement.
