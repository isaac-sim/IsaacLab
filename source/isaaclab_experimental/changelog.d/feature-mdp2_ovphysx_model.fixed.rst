* Fixed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_com` on OvPhysX, which takes center of mass
  poses, by storing and writing the poses of the centers of mass instead of their positions.
* Fixed the first reset on OvPhysX after startup events that change centers of mass or masses, which left the
  views of the root state stale: the environment now refreshes the scene data after its startup events.
* Fixed the commit after the reset events, which committed every field that the reset events write again, so that
  it undid model changes of events after an inferred commit, such as masses that an event randomizes after
  another selects mesh variants.
* Fixed :class:`~isaaclab_experimental.envs.MDP2Env` capturing the physics with action terms that cannot be captured,
  which apply before every physics step: their host work then ran only at capture. The physics now runs between the
  graphs with such actions, as :func:`~isaaclab_experimental.mdp2.actions_capturable` tells.
* Fixed action terms of no columns whose hooks launch kernels in the Warp backend, which failed to slice their empty
  range of the actions: they now get an empty action of their own.
