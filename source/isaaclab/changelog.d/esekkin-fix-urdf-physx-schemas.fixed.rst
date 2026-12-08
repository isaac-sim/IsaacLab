* Fixed URDF and MJCF conversion with the standalone importers failing with "Cannot find a valid schema" for
  PhysX schemas such as ``PhysicsJointStateAPI`` when the process had created prims first, for example by spawning
  a ground plane before a URDF robot. Importing :mod:`isaaclab` now exposes the ``physx-usd-schemas`` plugins
  before OpenUSD builds its schema registry, except where the Isaac Sim runtime registers its own.
