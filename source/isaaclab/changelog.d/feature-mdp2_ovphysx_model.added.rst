* Added :meth:`~isaaclab.physics.PhysicsManager.set_gravity_mask`, which sets the gravity of the masked worlds, and
  :attr:`~isaaclab.physics.PhysicsManager.per_world_gravity`, which tells whether each world has its own. Backends
  with one gravity for the scene set it to that of the first masked world, through
  :meth:`~isaaclab.physics.PhysicsManager.set_gravity`.
* Added :meth:`~isaaclab.assets.BaseArticulation.invalidate_state_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.invalidate_state_mask`, which do the work that state writes skip with
  ``skip_forward``, so that several writes can share it.
* Added :meth:`~isaaclab.assets.BaseArticulation.set_materials_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.set_materials_mask`, which set the friction and restitution of every
  shape of the masked bodies, per world and body.
* Added :attr:`~isaaclab.actuators.ActuatorCollection.stiffness`, :attr:`~isaaclab.actuators.ActuatorCollection.damping`
  and :meth:`~isaaclab.actuators.ActuatorCollection.set_gains_mask`, which read and write the PD gains of each joint
  where its actuator group keeps them: the solver's joint gains for implicit groups, the models' for explicit groups,
  and the controllers' for Newton-executed groups. Backends write the solver's through
  :meth:`~isaaclab.actuators.ActuatorControl.write_joint_gains_mask`.
* Added :meth:`~isaaclab.assets.BaseRigidObject.write_mesh_variant_to_sim_mask`, which selects the mesh variants of
  the masked environments.
* Added :meth:`~isaaclab.assets.BaseArticulation.set_shape_materials_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.set_shape_materials_mask`, which set the friction and restitution of each
  collision shape of the masked bodies, and :attr:`~isaaclab.assets.BaseArticulation.num_shapes` and
  :attr:`~isaaclab.assets.BaseRigidObject.num_shapes`, the number of shapes they take values of.
* Added ``strata`` to :class:`~isaaclab.envs.reset.ResetStateSampler` and
  :attr:`~isaaclab.envs.reset.ResetStateSamplerCfg.balance_iterations`, which balance the draws over the axes of the
  strata of the entries, such as reset strategies and objects, by iterative proportional fitting inside CUDA graphs,
  and :attr:`~isaaclab.envs.reset.ResetStateSampler.stratum_probabilities`.
