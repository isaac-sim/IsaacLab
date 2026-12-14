* **Breaking:** Changed the root of a non-floating articulation back to its root joint's world mount, the root that
  :meth:`newton.selection.ArticulationView.get_root_transforms` reports. A slider or hinge root joint now moves the base
  and leaves the root in place, and a root pose write moves the mount without changing the joint coordinates, so root
  and joint writes commute. Read the base from :attr:`~isaaclab_newton.assets.ArticulationData.body_link_pose_w`.
* Changed the root center-of-mass pose of a non-floating articulation to its root pose: the mount has no mass.
