* Fixed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_com` on OvPhysX, which takes center of mass
  poses, by storing and writing the poses of the centers of mass instead of their positions.
* Fixed the first reset on OvPhysX after startup events that change centers of mass or masses, which left the
  views of the root state stale: the environment now refreshes the scene data after its startup events.
