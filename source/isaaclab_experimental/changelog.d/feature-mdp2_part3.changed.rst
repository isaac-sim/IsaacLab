* Changed :data:`~isaaclab_experimental.mdp2.mdp.image_rgb` to observe a camera's RGB image channel first as
  ``float32``, scaled to [0, 1] and normalized by a ``mean`` and ``std`` per channel, as convolutional policies take
  it, instead of the ``uint8`` image as it is.
* Changed :class:`~isaaclab_experimental.envs.MDP2Env` to render the cameras and observe after the resets, so that new
  episodes start with their own images at one render per step. ``Step.OBSERVE`` follows ``Step.RENDER`` at the end of
  :attr:`~isaaclab_experimental.envs.MDP2EnvCfg.step`, ``ResetStep.RENDER`` and ``ResetStep.OBSERVE`` are removed,
  and only observations may read cameras. With ``compute_final_obs``, the cameras also render before the evaluation.
* Changed :func:`~isaaclab_experimental.mdp2.evaluate` to no longer observe, except the final observations, and
  :func:`~isaaclab_experimental.mdp2.observe` to observe every world, filling the histories of the masked worlds, which
  start new episodes. Observation histories are rings indexed by the steps that ``evaluate`` counts, so observing
  again rewrites the same observations. Update hooks of observation terms run in ``observe``, in every world.
* Renamed ``mdp2.mdp.joint_pos_out_of_manual_limit`` to
  :data:`~isaaclab_experimental.mdp2.mdp.joint_pos_out_of_bounds`, after its ``bounds`` parameter, to tell it apart
  from terms that read the asset's own limits.
* Changed :meth:`~isaaclab_experimental.mdp2.MDPBuilder.add_observation` to take the group's settings as a
  keyword-only :class:`~isaaclab_experimental.mdp2.ObservationGroup` instead of ``concatenate`` and ``shape``.
