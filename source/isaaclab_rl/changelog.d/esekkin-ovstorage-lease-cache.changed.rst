* Changed the play and export entry points to write the logs, videos and exported policies of a checkpoint given as a
  remote ``--checkpoint`` URL to the experiment's log root, because the retrieved checkpoint is lent from the asset
  cache and removed when the process exits. Local and published checkpoints keep writing to their run directory.
