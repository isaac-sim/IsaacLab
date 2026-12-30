isaaclab.sim.spawners
=====================

.. automodule:: isaaclab.sim.spawners

  .. rubric:: Submodules

  .. autosummary::

    shapes
    meshes
    lights
    sensors
    from_files
    materials
    wrappers

  .. rubric:: Classes

  .. autosummary::

    SpawnerCfg
    RigidObjectSpawnerCfg
    DeformableObjectSpawnerCfg

Spawners
--------

.. autoclass:: SpawnerCfg
    :members:
    :exclude-members: __init__

.. autoclass:: RigidObjectSpawnerCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autoclass:: DeformableObjectSpawnerCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

Shapes
------

.. automodule:: isaaclab.sim.spawners.shapes

  .. rubric:: Classes

  .. autosummary::

    ShapeCfg
    CableCfg
    CapsuleCfg
    ConeCfg
    CuboidCfg
    CylinderCfg
    SphereCfg

.. autoclass:: ShapeCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_cable

.. autoclass:: CableCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_capsule

.. autoclass:: CapsuleCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_cone

.. autoclass:: ConeCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_cuboid

.. autoclass:: CuboidCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_cylinder

.. autoclass:: CylinderCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_sphere

.. autoclass:: SphereCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

Meshes
------

.. automodule:: isaaclab.sim.spawners.meshes

  .. rubric:: Classes

  .. autosummary::

    MeshCfg
    MeshCapsuleCfg
    MeshConeCfg
    MeshCuboidCfg
    MeshCylinderCfg
    MeshRectangleCfg
    MeshSphereCfg

.. autoclass:: MeshCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_mesh_capsule

.. autoclass:: MeshCapsuleCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_mesh_cone

.. autoclass:: MeshConeCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_mesh_cuboid

.. autoclass:: MeshCuboidCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_mesh_cylinder

.. autoclass:: MeshCylinderCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_mesh_rectangle

.. autoclass:: MeshRectangleCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_mesh_sphere

.. autoclass:: MeshSphereCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

Lights
------

.. automodule:: isaaclab.sim.spawners.lights

  .. rubric:: Classes

  .. autosummary::

    LightCfg
    CylinderLightCfg
    DiskLightCfg
    DistantLightCfg
    DomeLightCfg
    SphereLightCfg

.. autofunction:: spawn_light

.. autoclass:: LightCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: CylinderLightCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: DiskLightCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: DistantLightCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: DomeLightCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: SphereLightCfg
    :members:
    :exclude-members: __init__, func

Sensors
-------

.. automodule:: isaaclab.sim.spawners.sensors

  .. rubric:: Classes

  .. autosummary::

    PinholeCameraCfg
    FisheyeCameraCfg
    OpenCvDistortionCfg
    OpenCvPinholeDistortionCfg
    OpenCvFisheyeDistortionCfg

.. autofunction:: spawn_camera

.. autoclass:: PinholeCameraCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: FisheyeCameraCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: OpenCvDistortionCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: OpenCvPinholeDistortionCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: OpenCvFisheyeDistortionCfg
    :members:
    :exclude-members: __init__, func

From Files
----------

.. automodule:: isaaclab.sim.spawners.from_files

  .. rubric:: Classes

  .. autosummary::

    UrdfFileCfg
    UsdFileCfg
    AssemblyCfg
    PartCfg
    MeshFileCfg
    GroundPlaneCfg

.. autofunction:: spawn_from_urdf

.. autoclass:: UrdfFileCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_from_usd

.. autoclass:: UsdFileCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_assembly

.. autoclass:: AssemblyCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: PartCfg
    :members:
    :exclude-members: __init__

.. autofunction:: spawn_from_mesh

.. autoclass:: MeshFileCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_ground_plane

.. autoclass:: GroundPlaneCfg
    :members:
    :exclude-members: __init__, func

Materials
---------

.. automodule:: isaaclab.sim.spawners.materials

  .. rubric:: Classes

  .. autosummary::

    VisualMaterialCfg
    PreviewSurfaceCfg
    PbrMdlCfg
    MdlFileCfg
    GlassMdlCfg
    PhysicsMaterialCfg
    CableMaterialCfg
    RigidBodyMaterialBaseCfg
    RigidBodyMaterialFragment
    UsdPhysicsRigidBodyMaterialCfg
    DeformableMaterialFragment
    OmniPhysicsDeformableMaterialCfg
    OmniPhysicsSurfaceDeformableMaterialCfg
    DeformableBodyMaterialBaseCfg
    SurfaceDeformableBodyMaterialBaseCfg
    DeformableBodyMaterialCfg
    SurfaceDeformableBodyMaterialCfg

Visual Materials
~~~~~~~~~~~~~~~~

For USD assets, setting ``visual_material_path=None`` applies the supplied material inputs to
connected surface shaders without replacing textures or bindings, with or without Kit.
Preview configs use the universal surface output; MDL configs use the MDL output. Choose a config
that matches the authored shader and set inputs to ``None`` to leave them unchanged. For materials
inside instances, set ``UsdFileCfg.make_uninstanceable=True``. A named ``visual_material_path``
creates and binds a replacement material only when Kit is available.

.. autoclass:: VisualMaterialCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_preview_surface

.. autoclass:: PreviewSurfaceCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: PbrMdlCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_from_mdl_file

.. autoclass:: MdlFileCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: GlassMdlCfg
    :members:
    :exclude-members: __init__, func

Physical Materials
~~~~~~~~~~~~~~~~~~

.. autoclass:: PhysicsMaterialCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: CableMaterialCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_physics_material

.. autofunction:: spawn_rigid_body_material

.. autoclass:: RigidBodyMaterialBaseCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_physics_material_from_fragments

.. autofunction:: spawn_rigid_body_material_from_fragments

.. autoclass:: RigidBodyMaterialFragment
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autoclass:: UsdPhysicsRigidBodyMaterialCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. deprecated:: 3.0.0

    ``RigidBodyMaterialCfg`` is an alias for
    :class:`~isaaclab_ov.sim.spawners.materials.PhysxRigidBodyMaterialCfg`.
    Use the PhysX configuration directly.

.. autoclass:: DeformableMaterialFragment
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autoclass:: OmniPhysicsDeformableMaterialCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autoclass:: OmniPhysicsSurfaceDeformableMaterialCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autofunction:: spawn_deformable_body_material

.. autoclass:: DeformableBodyMaterialBaseCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autoclass:: SurfaceDeformableBodyMaterialBaseCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. note::

    Backend-specific deformable material cfgs live in
    :mod:`isaaclab_ov.sim.spawners.materials` and
    :mod:`isaaclab_newton.sim.spawners.materials`. The legacy default names below
    are forwarded to the deprecated PhysX aliases for compatibility.

.. autoclass:: DeformableBodyMaterialCfg
    :no-index:
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

.. autoclass:: SurfaceDeformableBodyMaterialCfg
    :no-index:
    :members:
    :show-inheritance:
    :exclude-members: __init__, func

Wrappers
--------

.. automodule:: isaaclab.sim.spawners.wrappers

  .. rubric:: Classes

  .. autosummary::

    MultiAssetSpawnerCfg
    MultiUsdFileCfg
    SimReadyUsdFileCfg

.. autofunction:: spawn_multi_asset

.. autoclass:: MultiAssetSpawnerCfg
    :members:
    :exclude-members: __init__, func

.. autofunction:: spawn_multi_usd_file

.. autoclass:: MultiUsdFileCfg
    :members:
    :exclude-members: __init__, func

.. autoclass:: SimReadyUsdFileCfg
    :members:
    :exclude-members: __init__, func
