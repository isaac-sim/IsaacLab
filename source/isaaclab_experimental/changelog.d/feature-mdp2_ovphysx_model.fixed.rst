* Fixed :data:`~isaaclab_experimental.mdp2.mdp.randomize_rigid_body_com` on OvPhysX, which takes center of mass
  poses, by storing and writing the poses of the centers of mass instead of their positions.
* Fixed resets on OvPhysX writing the root state that the asset had before them in some worlds. OvPhysX refreshes
  stale asset data from the simulation before writing it, which overwrote the root pose and velocity that the reset
  events wrote, so MDP2 now writes a copy of them.
