* Fixed ``--checkpoint pretrained`` loading the published checkpoint for another ``--agent`` configuration, such as
  RSL-RL SAC or skrl IPPO. Those configurations now fetch their own checkpoint name and report when none is published.
