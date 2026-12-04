* Added config-owned native actuator layouts for translating custom Lab configs to Newton USD components,
  using Newton's schema registry to preserve supported asset actuators.
* Added deferred native actuator state allocation for Newton component model/solver binding.
* Added stock native-layout reuse through config inheritance and drive-schema replacement that preserves field defaults.
* Rejected components and battery supplies the PhysX/OVPhysX Newton adapter cannot execute and removed component
  properties using USD ownership, replacing the actuator prim when ownership is unavailable.
* Rejected native actuator layouts that name schemas not registered with Newton before authoring.
