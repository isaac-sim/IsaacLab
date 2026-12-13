* **Breaking:** Removed ``isaaclab.actuators.newton.adapter.LightArticulationView``, which borrowed private
  Newton selection internals to serve actuator parameter access on PhysX and OVPhysX. Return
  ``NewtonActuatorSelection(actuators=..., joint_dof_indices=...)`` without a view instead.
