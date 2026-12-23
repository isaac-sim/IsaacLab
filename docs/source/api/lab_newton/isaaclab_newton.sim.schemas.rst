isaaclab_newton.sim.schemas
===========================

.. automodule:: isaaclab_newton.sim.schemas

  Newton-targeted schema configuration classes. Each cfg below extends a
  solver-common base in :mod:`isaaclab.sim.schemas` with Newton-namespaced
  attributes (``newton:*``) or solver-specific attributes (``mjc:*`` for
  Newton's MuJoCo solver). MuJoCo cfgs subclass their Newton counterpart
  because MuJoCo is one of Newton's solver options.

  See :doc:`/source/concepts/schema_cfgs` for the design and
  when to use each class.

  .. rubric:: Newton-targeted (family roots)

  .. autosummary::

    NewtonDeformableBodyPropertiesCfg
    NewtonRigidBodyPropertiesCfg
    NewtonJointDrivePropertiesCfg
    NewtonCollisionPropertiesCfg
    NewtonMeshCollisionPropertiesCfg
    NewtonSDFCollisionPropertiesCfg
    NewtonMaterialPropertiesCfg
    NewtonArticulationRootPropertiesCfg

  .. rubric:: MuJoCo-solver-specific

  .. autosummary::

    MujocoCollisionCfg
    MujocoRigidBodyPropertiesCfg
    MujocoJointDrivePropertiesCfg

  .. rubric:: MPM-solver-specific

  .. autosummary::

    MPMCollisionCfg

.. currentmodule:: isaaclab_newton.sim.schemas

Deformable Body
---------------

.. autoclass:: NewtonDeformableBodyPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

Schema define and modify functions remain unified in
:mod:`isaaclab.sim.schemas`.

Rigid Body
----------

.. autoclass:: NewtonRigidBodyPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autoclass:: MujocoRigidBodyPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

Joint Drive
-----------

.. autoclass:: NewtonJointDrivePropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autoclass:: MujocoJointDrivePropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

Collision
---------

.. autoclass:: MujocoCollisionCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autofunction:: mujoco_collision_cfg_for_load

.. autofunction:: predict_contact_depth

.. autoclass:: MPMCollisionCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autoclass:: NewtonCollisionPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autoclass:: NewtonMeshCollisionPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

.. autoclass:: NewtonSDFCollisionPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

Material
--------

.. autoclass:: NewtonMaterialPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__

Articulation Root
-----------------

.. autoclass:: NewtonArticulationRootPropertiesCfg
    :members:
    :show-inheritance:
    :exclude-members: __init__


Additional Public Classes
-------------------------

The following classes are part of the public :mod:`isaaclab_newton.sim.schemas` API.

.. currentmodule:: isaaclab_newton.sim.schemas

.. autosummary::
   :nosignatures:

   MujocoFixedTendonCfg
   MujocoJointCfg
   MujocoRigidBodyCfg
   NewtonArticulationCfg
   NewtonCollisionCfg
   NewtonJointCfg
   NewtonMeshCollisionCfg
   NewtonSDFCollisionCfg

.. autoclass:: MujocoFixedTendonCfg
   :show-inheritance:

.. autoclass:: MujocoJointCfg
   :show-inheritance:

.. autoclass:: MujocoRigidBodyCfg
   :show-inheritance:

.. autoclass:: NewtonArticulationCfg
   :show-inheritance:

.. autoclass:: NewtonCollisionCfg
   :show-inheritance:

.. autoclass:: NewtonJointCfg
   :show-inheritance:

.. autoclass:: NewtonMeshCollisionCfg
   :show-inheritance:

.. autoclass:: NewtonSDFCollisionCfg
   :show-inheritance:
