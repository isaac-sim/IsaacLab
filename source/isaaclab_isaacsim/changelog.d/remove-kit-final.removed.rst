* **Breaking:** Removed the Kit backend. ``isaaclab_isaacsim`` remains an empty package with no runtime
  dependencies. Use ``isaaclab_ov`` (OVPhysX) or ``isaaclab_newton`` for physics and OVRTX for rendering.
  The following modules and APIs were removed.

  * ``isaaclab_isaacsim.physics``: ``PhysxManager``, ``IsaacEvents``, ``PhysxCfg`` and ``PhysxBackendCfg``.
  * ``isaaclab_isaacsim.assets``: the PhysX ``Articulation``, ``RigidObject``, ``RigidObjectCollection``,
    ``DeformableObject`` and ``SurfaceGripper``, with their data and configuration classes.
  * ``isaaclab_isaacsim.sensors``: the PhysX ``ContactSensor``, ``FrameTransformer``, ``Imu``,
    ``JointWrenchSensor``, ``Pva``, ``RayCaster``, ``RayCasterCamera``, ``MultiMeshRayCaster`` and
    ``MultiMeshRayCasterCamera``.
  * ``isaaclab_isaacsim.cloner``: ``PhysxReplicateContext`` and ``physx_replicate``.
  * ``isaaclab_isaacsim.envs.mdp``: the PhysX randomization events.
  * ``isaaclab_isaacsim.sim.views``: ``FabricFrameView``; ``isaaclab_isaacsim.sim.usd_export``: ``UsdExporter``.
  * ``isaaclab_isaacsim.renderers``: ``IsaacRtxRendererGlobalSettingsCfg``, the Isaac RTX settings helpers,
    ``FabricBackend`` and ``FabricBackendCfg``.
  * ``isaaclab_isaacsim.app``: ``KitLauncher``, ``KitStageBackend`` and ``KitStageBackendCfg``.
  * ``isaaclab_isaacsim.benchmark`` and the PhysX asset and sensor benchmarks.
  * The deprecated ``isaaclab_physx`` alias package.
