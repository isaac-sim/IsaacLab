* Fixed the computed and applied efforts of implicit actuators reading the joint state of an earlier physics step on
  PhysX when the articulation keeps the backend joint order: :class:`~isaaclab.actuators.ActuatorCollection` now
  refreshes the joint state before computing them.
